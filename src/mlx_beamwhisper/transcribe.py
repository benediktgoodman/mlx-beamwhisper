"""``transcribe()``: openai-whisper's long-form transcription loop, on MLX.

A rewrite of upstream mlx-whisper's ``transcribe()`` with the same output, laid out so that
each step can be read and changed on its own:

- **Arguments**: ``transcribe()`` validates them with ``validate_call`` and uses them as
  they are. ``**decode_options`` are passed through to ``DecodingOptions`` unvalidated.
- **Data and state** (``Thresholds``, ``Window``, ``Decoded``, ``Segment``, ``WindowOutcome``,
  ``SequentialState``, ``Context``): BaseModels built with ``model_construct`` (not
  validated), each with the steps that work on its own data: ``Decoded`` splits its tokens
  into segments and finds the next seek, ``SequentialState`` commits a window, ``Context``
  (what stays fixed during a transcription) cuts, encodes, decodes and aligns windows. Steps
  return new data instead of changing their inputs; the loop's state changes only in
  ``SequentialState.commit`` and where ``transcribe_sequential`` skips a window.
- **Side effects** (MLX cache limit, model cache, progress bar, printing) are all in
  ``transcribe()``.

Chunked long-form decoding is ``chunked.transcribe_chunked``.
"""

from __future__ import annotations

import inspect
import sys
import warnings
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Any, Literal

import mlx.core as mx
import numpy as np
import tqdm
from mlx_whisper.audio import (
    FRAMES_PER_SECOND,
    HOP_LENGTH,
    N_FRAMES,
    N_SAMPLES,
    SAMPLE_RATE,
    log_mel_spectrogram,
    pad_or_trim,
)
from mlx_whisper.timing import add_word_timestamps
from mlx_whisper.tokenizer import LANGUAGES, get_tokenizer
from mlx_whisper.transcribe import _format_timestamp
from pydantic import BaseModel, ConfigDict, Field, validate_call

from .chunked import transcribe_chunked
from .decoding import DecodingOptions, DecodingResult
from .load_models import load_model


if TYPE_CHECKING:
    from collections.abc import Callable


ANOMALY_PUNCTUATION = "\"'“¿([{-\"'.。,，!！?？:：”)]}、"
DEFAULT_PREPEND = "\"'“¿([{-"
DEFAULT_APPEND = "\"'.。,，!！?？:：”)]}、"
RESULT_STATS = ("temperature", "avg_logprob", "compression_ratio", "no_speech_prob")

NonNegative = Annotated[float, Field(ge=0)]
ChunkLength = Annotated[float, Field(gt=0, le=30)]
BatchSize = Annotated[int, Field(ge=1)]


class Thresholds(BaseModel):
    """When a decode is retried at the next temperature, and when a window counts as silent."""

    model_config = ConfigDict(frozen=True)

    compression_ratio_threshold: float | None = 2.4
    logprob_threshold: float | None = -1.0
    no_speech_threshold: float | None = 0.6

    def needs_retry(self, result: DecodingResult) -> bool:
        """Decode again at the next temperature: too repetitive or too improbable, and not
        silence."""
        no_speech = self.no_speech_threshold
        if no_speech is not None and result.no_speech_prob > no_speech:
            return False
        ratio, logprob = self.compression_ratio_threshold, self.logprob_threshold
        too_repetitive = ratio is not None and result.compression_ratio > ratio
        too_improbable = logprob is not None and result.avg_logprob < logprob
        return too_repetitive or too_improbable

    def is_silent(self, result: DecodingResult) -> bool:
        """No speech: high no-speech probability, unless the text is probable enough anyway."""
        no_speech, logprob = self.no_speech_threshold, self.logprob_threshold
        if no_speech is None:
            return False
        if logprob is not None and result.avg_logprob > logprob:
            return False
        return result.no_speech_prob > no_speech


class Window(BaseModel):
    """One 30 s decoding window: ``size`` frames of content from ``seek``, mel padded to N_FRAMES."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    seek: int
    size: int
    mel: mx.array

    @property
    def time_offset(self) -> float:
        return float(self.seek * HOP_LENGTH / SAMPLE_RATE)

    @property
    def duration(self) -> float:
        return self.size * HOP_LENGTH / SAMPLE_RATE

    @property
    def end_time(self) -> float:
        return float((self.seek + N_FRAMES) * HOP_LENGTH / SAMPLE_RATE)


class Segment(BaseModel):
    """An output segment. ``to_dict`` gives openai-whisper's segment dict."""

    id: int | None = None
    seek: int
    start: float
    end: float
    text: str
    tokens: list[int]
    temperature: float
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float
    words: list[dict[str, Any]] | None = None

    @property
    def is_empty(self) -> bool:
        return self.start == self.end or self.text.strip() == ""

    def cleared(self) -> Segment:
        """An empty segment keeps its place but loses its text, tokens and words."""
        return self.model_copy(update={"text": "", "tokens": [], "words": []})

    def aligned(self, timed: dict[str, Any]) -> Segment:
        """With the start, end and words ``add_word_timestamps`` gave its dict."""
        return self.model_copy(
            update={
                "start": timed["start"],
                "end": timed["end"],
                "words": timed.get("words"),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self if not (k == "words" and v is None)}


class Decoded(BaseModel):
    """A window's decoding result, with the layout of its timestamp tokens."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    result: DecodingResult
    tokens: np.ndarray
    single_timestamp_ending: bool
    consecutive: list[int]
    timestamp_begin: int
    input_stride: int

    @classmethod
    def read(
        cls, result: DecodingResult, timestamp_begin: int, input_stride: int
    ) -> Decoded:
        tokens = np.array(result.tokens)
        is_ts = tokens >= timestamp_begin
        consecutive = np.where(np.logical_and(is_ts[:-1], is_ts[1:]))[0] + 1
        return cls.model_construct(
            result=result,
            tokens=tokens,
            single_timestamp_ending=is_ts[-2:].tolist() == [False, True],
            consecutive=consecutive.tolist(),
            timestamp_begin=timestamp_begin,
            input_stride=input_stride,
        )

    @property
    def time_precision(self) -> float:
        return self.input_stride * HOP_LENGTH / SAMPLE_RATE

    def segments(self, window: Window, tokenizer) -> list[Segment]:
        """Cut the tokens into segments at each "<|t1|><|t2|>" pair (absolute seconds).

        An unfinished last segment (no closing timestamp) is left out; the next window starts
        there. Without any pair, the whole output is one segment, ending at its last timestamp
        if any.
        """
        tokens, tb, offset = self.tokens, self.timestamp_begin, window.time_offset
        if not self.consecutive:
            duration = window.duration
            timestamps = tokens[(tokens >= tb).nonzero()[0]]
            if len(timestamps) > 0 and timestamps[-1].item() != tb:
                duration = (timestamps[-1].item() - tb) * self.time_precision
            return [self._segment(tokens, offset, offset + duration, window, tokenizer)]

        slices = list(self.consecutive)
        if self.single_timestamp_ending:
            slices.append(len(tokens))
        segments, last = [], 0
        for cur in slices:
            toks = tokens[last:cur]
            start_pos = toks[0].item() - tb if toks[0].item() >= tb else 0
            end_pos = toks[-1].item() - tb
            start = offset + start_pos * self.time_precision
            end = offset + end_pos * self.time_precision
            segments.append(self._segment(toks, start, end, window, tokenizer))
            last = cur
        return segments

    def _segment(
        self, tokens: np.ndarray, start: float, end: float, window: Window, tokenizer
    ) -> Segment:
        tokens = tokens.tolist()
        return Segment.model_construct(
            seek=window.seek,
            start=start,
            end=end,
            text=tokenizer.decode([t for t in tokens if t < tokenizer.eot]),
            tokens=tokens,
            **{k: getattr(self.result, k) for k in RESULT_STATS},
        )

    def next_seek(self, window: Window, early_end_resume_s: float | None) -> int:
        """Where the next window starts, from the token layout alone (before word timing)."""
        if not self.consecutive:
            return window.seek + window.size

        last_ts_pos = self.tokens[-1].item() - self.timestamp_begin
        unread_s = (window.size - last_ts_pos * self.input_stride) / FRAMES_PER_SECOND
        if (
            self.single_timestamp_ending
            and early_end_resume_s is not None
            and last_ts_pos > 0
            and unread_s > early_end_resume_s
        ):
            return window.seek + last_ts_pos * self.input_stride
        if self.single_timestamp_ending:
            return window.seek + window.size
        last_pair_end = (
            self.tokens[self.consecutive[-1] - 1].item() - self.timestamp_begin
        )
        return window.seek + last_pair_end * self.input_stride


class WindowOutcome(BaseModel):
    """What a window produced, and where the next window starts."""

    segments: list[Segment]
    seek: int
    discard: bool = False


class SequentialState(BaseModel):
    seek: int
    tokens: list[int]
    prompt_reset_since: int = 0
    segments: list[Segment] = Field(default_factory=list)
    last_speech_timestamp: float = 0.0

    @property
    def prompt(self) -> list[int]:
        return self.tokens[self.prompt_reset_since :]

    def commit(
        self,
        outcome: WindowOutcome,
        result: DecodingResult,
        condition_on_previous_text: bool,
    ) -> None:
        """Add a window's outcome: number its segments (empty ones cleared), extend the
        prompt, move to its seek."""
        end = last_end(outcome.segments)
        if end is not None:
            self.last_speech_timestamp = end
        segments = [
            (seg.cleared() if seg.is_empty else seg).model_copy(update={"id": i})
            for i, seg in enumerate(outcome.segments, start=len(self.segments))
        ]
        self.segments.extend(segments)
        self.tokens.extend(t for seg in segments for t in seg.tokens)
        if not condition_on_previous_text or result.temperature > 0.5:
            self.prompt_reset_since = len(self.tokens)
        self.seek = outcome.seek


class Context(BaseModel):
    """What stays fixed during one transcription (model, audio, settings), and the steps
    that work with it."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    model: Any
    tokenizer: Any
    mel: mx.array
    content_frames: int
    dtype: Any
    decode_options: dict[str, Any]
    temperatures: tuple[float, ...]
    thresholds: Thresholds
    condition_on_previous_text: bool
    word_timestamps: bool
    prepend_punctuations: str
    append_punctuations: str
    silence_padding: bool
    hallucination_silence_threshold: float | None
    early_end_resume_s: float | None

    @property
    def input_stride(self) -> int:
        return N_FRAMES // self.model.dims.n_audio_ctx

    def cut_window(self, seek: int, clip_end: int) -> Window:
        size = min(N_FRAMES, self.content_frames - seek, clip_end - seek)
        if self.silence_padding and seek + size >= self.content_frames:
            frames = self.mel[seek : seek + N_FRAMES]
        else:
            frames = self.mel[seek : seek + size]
        mel = pad_or_trim(frames, N_FRAMES, axis=-2).astype(self.dtype)
        return Window.model_construct(seek=seek, size=size, mel=mel)

    def encode(self, window: Window) -> mx.array:
        """The window's encoder output. Every temperature and the word timing use it: it's what
        model.decode would compute from the mel itself (same input, dtype, batch of one)."""
        return self.model.encoder(window.mel[None])[0]

    def decode(self, features: mx.array, prompt: list[int]) -> DecodingResult:
        """Decode at each temperature in turn until a result doesn't need a retry; the last
        temperature's result is kept either way."""
        *retries, last = self.temperatures
        for t in retries:
            result = self.model.decode(
                features, decoding_options(self.decode_options, t, prompt)
            )
            if not self.thresholds.needs_retry(result):
                return result
        return self.model.decode(
            features, decoding_options(self.decode_options, last, prompt)
        )

    def read(self, result: DecodingResult) -> Decoded:
        return Decoded.read(result, self.tokenizer.timestamp_begin, self.input_stride)

    def align_words(
        self,
        segments: list[Segment],
        window: Window,
        features: mx.array,
        last_speech: float,
    ) -> list[Segment]:
        """Upstream ``add_word_timestamps`` on copies of the segments: words, adjusted
        start/end. ``Whisper.forward_with_cross_qk`` takes the features in place of the mel
        and skips the encoder."""
        dicts = [dict(s) for s in segments]
        add_word_timestamps(
            segments=dicts,
            model=self.model,
            tokenizer=self.tokenizer,
            mel=features,
            num_frames=window.size,
            last_speech_timestamp=last_speech,
            prepend_punctuations=self.prepend_punctuations,
            append_punctuations=self.append_punctuations,
        )
        return [seg.aligned(d) for seg, d in zip(segments, dicts, strict=True)]

    def place_words(
        self,
        outcome: WindowOutcome,
        decoded: Decoded,
        window: Window,
        features: mx.array,
        last_speech: float,
    ) -> WindowOutcome:
        """Word timestamps for a window, and the seek they imply."""
        segments = self.align_words(outcome.segments, window, features, last_speech)
        seek = outcome.seek
        if not decoded.single_timestamp_ending:
            end = last_end(segments)
            if end is not None and end > window.time_offset:
                seek = round(end * FRAMES_PER_SECOND)

        outcome = WindowOutcome.model_construct(segments=segments, seek=seek)
        threshold = self.hallucination_silence_threshold
        if threshold is not None:
            outcome = skip_hallucinations(
                outcome,
                decoded,
                window,
                threshold=threshold,
                last_speech=last_speech,
                content_frames=self.content_frames,
            )
        return outcome


def pick(
    args: dict[str, Any], target: Callable[..., Any] | type[BaseModel]
) -> dict[str, Any]:
    """The entries of ``args`` that ``target`` (a function or a BaseModel) takes by name."""
    if isinstance(target, type):
        names = target.model_fields
    else:
        names = inspect.signature(target).parameters
    return {k: v for k, v in args.items() if k in names}


@lru_cache(maxsize=1)
def get_model(path_or_hf_repo: str, dtype: mx.Dtype):
    """The last model loaded, reloaded when the path or dtype changes."""
    return load_model(path_or_hf_repo, dtype=dtype)


def detect_language(model, mel: mx.array, dtype: mx.Dtype, verbose: bool | None) -> str:
    """Most probable language code over the first 30 s ("en" for an English-only model)."""
    if not model.is_multilingual:
        return "en"
    if verbose:
        print(
            "Detecting language using up to the first 30 seconds. "
            "Use the `language` decoding option to specify the language"
        )
    _, probs = model.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(dtype))
    language = max(probs, key=probs.get)
    if verbose is not None:
        print(f"Detected language: {LANGUAGES[language].title()}")
    return language


def clip_seconds(clip_timestamps: str | list[float]) -> list[float]:
    """``clip_timestamps`` as a list: ``"1.5,3"`` is ``[1.5, 3.0]``, ``""`` is ``[]``."""
    if not isinstance(clip_timestamps, str):
        return clip_timestamps
    return [float(ts) for ts in clip_timestamps.split(",")] if clip_timestamps else []


def check_chunked(
    clips: list[float],
    hallucination_silence_threshold: float | None,
    early_end_resume_s: float | None,
    chunk_length_s: float,
    stride_length_s: float,
) -> None:
    """Chunked mode's limits, checked before the model loads (``plan_chunks`` checks the
    hop again, with the same arithmetic and message)."""
    unsupported = {
        "clip_timestamps": clips != [0.0],
        "hallucination_silence_threshold": hallucination_silence_threshold is not None,
        "early_end_resume_s": early_end_resume_s is not None,
    }
    if bad := [k for k, v in unsupported.items() if v]:
        raise ValueError(f"long_form='chunked' does not support: {', '.join(bad)}")
    hop = round(chunk_length_s * FRAMES_PER_SECOND) - 2 * round(
        stride_length_s * FRAMES_PER_SECOND
    )
    if hop <= 0:
        raise ValueError("chunk_length_s must be larger than 2 * stride_length_s")


def parse_clips(
    clip_timestamps: list[float], content_frames: int
) -> list[tuple[int, int]]:
    """(start, end) mel frames of each clip; a missing last end is the end of the audio."""
    points = [round(ts * FRAMES_PER_SECOND) for ts in clip_timestamps]
    if len(points) == 0:
        points.append(0)
    if len(points) % 2 == 1:
        points.append(content_frames)
    else:
        points[-1] = min(content_frames, points[-1])
    return list(zip(points[::2], points[1::2], strict=True))


def decoding_options(
    decode_options: dict[str, Any], temperature: float, prompt: list[int]
) -> DecodingOptions:
    kwargs: dict[str, Any] = {**decode_options, "prompt": prompt}
    if temperature > 0:
        for key in ("beam_size", "patience", "beam_scorer"):
            kwargs.pop(key, None)
    else:
        kwargs.pop("best_of", None)
    return DecodingOptions(**kwargs, temperature=temperature)


def last_end(segments: list[Segment]) -> float | None:
    """End of the last word, else of the last segment (upstream ``_get_end``)."""
    return next(
        (w["end"] for s in reversed(segments) for w in reversed(s.words or [])),
        segments[-1].end if segments else None,
    )


def word_anomaly_score(word: dict[str, Any]) -> float:
    """Very long, very short and improbable words score high."""
    probability = word.get("probability", 0.0)
    duration = word["end"] - word["start"]
    score = 0.0
    if probability < 0.15:
        score += 1.0
    if duration < 0.133:
        score += (0.133 - duration) * 15
    if duration > 2.0:
        score += duration - 2.0
    return score


def is_segment_anomaly(segment: Segment | None) -> bool:
    if segment is None or not segment.words:
        return False
    words = [w for w in segment.words if w["word"] not in ANOMALY_PUNCTUATION][:8]
    score = sum(word_anomaly_score(w) for w in words)
    return score >= 3 or score + 0.01 >= len(words)


def next_words_segment(segments: list[Segment]) -> Segment | None:
    return next((s for s in segments if s.words), None)


def skip_hallucinations(
    outcome: WindowOutcome,
    decoded: Decoded,
    window: Window,
    *,
    threshold: float,
    last_speech: float,
    content_frames: int,
) -> WindowOutcome:
    """``hallucination_silence_threshold``: skip silence before possible hallucinations."""
    segments, seek = outcome.segments, outcome.seek
    content_duration = float(content_frames * HOP_LENGTH / SAMPLE_RATE)
    offset = window.time_offset

    if not decoded.single_timestamp_ending:
        end = last_end(segments)
        if end is not None and end > offset:
            if window.end_time - end > threshold:
                seek = round(end * FRAMES_PER_SECOND)
            else:
                seek = window.seek + window.size

    first = next_words_segment(segments)
    if first is not None and is_segment_anomaly(first):
        gap = first.start - offset
        if gap > threshold:
            return WindowOutcome.model_construct(
                segments=[],
                seek=window.seek + round(gap * FRAMES_PER_SECOND),
                discard=True,
            )

    hal_last_end = last_speech
    for si, segment in enumerate(segments):
        if not segment.words:
            continue
        if is_segment_anomaly(segment):
            following = next_words_segment(segments[si + 1 :])
            hal_next_start = (
                following.words[0]["start"]
                if following is not None and following.words
                else offset + window.duration
            )
            silence_before = (
                segment.start - hal_last_end > threshold
                or segment.start < threshold
                or segment.start - offset < 2.0
            )
            silence_after = (
                hal_next_start - segment.end > threshold
                or is_segment_anomaly(following)
                or window.end_time - segment.end < 2.0
            )
            if silence_before and silence_after:
                seek = round(max(offset + 1, segment.start) * FRAMES_PER_SECOND)
                if content_duration - segment.end < threshold:
                    seek = content_frames
                return WindowOutcome.model_construct(segments=segments[:si], seek=seek)
        hal_last_end = segment.end
    return WindowOutcome.model_construct(segments=segments, seek=seek)


def transcribe_sequential(
    ctx: Context,
    initial_prompt_tokens: list[int],
    clip_timestamps: list[float],
    on_window: Callable[[list[Segment], int, int], None] = lambda *_: None,
) -> SequentialState:
    """openai-whisper's long-form loop. ``on_window(segments, window_seek, next_seek)`` is called
    for each window that produces output, before empty segments are cleared."""
    clips = parse_clips(clip_timestamps, ctx.content_frames)
    state = SequentialState.model_construct(
        seek=clips[0][0], tokens=list(initial_prompt_tokens)
    )

    for _, clip_end in clips:
        while state.seek < clip_end:
            window = ctx.cut_window(state.seek, clip_end)
            features = ctx.encode(window)
            result = ctx.decode(features, state.prompt)
            if ctx.thresholds.is_silent(result):
                state.seek += window.size
                continue

            decoded = ctx.read(result)
            outcome = WindowOutcome.model_construct(
                segments=decoded.segments(window, ctx.tokenizer),
                seek=decoded.next_seek(window, ctx.early_end_resume_s),
            )
            if ctx.word_timestamps:
                last_speech = state.last_speech_timestamp
                outcome = ctx.place_words(
                    outcome, decoded, window, features, last_speech
                )
                if outcome.discard:
                    state.seek = outcome.seek
                    continue

            on_window(outcome.segments, window.seek, outcome.seek)
            state.commit(outcome, result, ctx.condition_on_previous_text)
    return state


def _console_safe(text: str) -> str:
    encoding = sys.getdefaultencoding()
    if encoding == "utf-8":
        return text
    return text.encode(encoding, errors="replace").decode(encoding)


def _print_segments(
    segments: list[Segment] | list[dict[str, Any]], verbose: bool | None
) -> None:
    if not verbose:
        return
    for segment in segments:
        seg = segment if isinstance(segment, dict) else dict(segment)
        line = f"[{_format_timestamp(seg['start'])} --> {_format_timestamp(seg['end'])}] {seg['text']}"
        print(_console_safe(line))


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def transcribe(
    audio: str | np.ndarray | mx.array,
    *,
    path_or_hf_repo: str = "mlx-community/whisper-turbo",
    verbose: bool | None = None,
    temperature: float | tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    compression_ratio_threshold: float | None = 2.4,
    logprob_threshold: float | None = -1.0,
    no_speech_threshold: float | None = 0.6,
    condition_on_previous_text: bool = True,
    initial_prompt: str | None = None,
    word_timestamps: bool = False,
    prepend_punctuations: str = DEFAULT_PREPEND,
    append_punctuations: str = DEFAULT_APPEND,
    clip_timestamps: str | list[float] = "0",
    hallucination_silence_threshold: float | None = None,
    silence_padding: bool = False,
    cache_limit_mb: NonNegative | None = 1024,
    early_end_resume_s: NonNegative | None = None,
    long_form: Literal["sequential", "chunked"] = "sequential",
    chunk_length_s: ChunkLength = 28.0,
    stride_length_s: NonNegative = 10.0,
    batch_size: BatchSize = 4,
    **decode_options: Any,
) -> dict[str, Any]:
    """Transcribe an audio file using Whisper.

    The model is loaded once and kept for later calls with the same path and dtype.

    Parameters
    ----------
    audio : str or np.ndarray or mx.array
        Path to an audio file, or a 16 kHz mono waveform.
    path_or_hf_repo : str, default "mlx-community/whisper-turbo"
        Local path to the MLX-converted Whisper model, or a Hugging Face Hub repo with MLX
        weights.
    verbose : bool or None, default None
        True prints each segment as it's decoded, False shows a progress bar, None shows
        nothing.
    temperature : float or tuple of float, default (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        Sampling temperature, or a tuple of temperatures tried in turn while a window's
        decode fails ``compression_ratio_threshold`` or ``logprob_threshold``. At 0 the
        decode is greedy, or beam search if ``beam_size`` is set.
    compression_ratio_threshold : float or None, default 2.4
        A decode whose gzip compression ratio is above this counts as failed (too
        repetitive). None disables the check.
    logprob_threshold : float or None, default -1.0
        A decode whose average token log probability is below this counts as failed. None
        disables the check.
    no_speech_threshold : float or None, default 0.6
        A window counts as silent and is skipped when its no-speech probability is above
        this and its average log probability is below ``logprob_threshold``. None disables
        the check.
    condition_on_previous_text : bool, default True
        Give the previous window's text to the next window as a prompt. Turning it off makes
        the text less consistent across windows, but the model less likely to get stuck
        repeating itself or drifting out of sync.
    initial_prompt : str or None, default None
        Text given as the prompt for the first window, e.g. to prime vocabulary, names or
        spelling.
    word_timestamps : bool, default False
        Add word-level timestamps to each segment (cross-attention and dynamic time
        warping).
    prepend_punctuations : str, default DEFAULT_PREPEND
        With ``word_timestamps``, these characters are merged into the next word.
    append_punctuations : str, default DEFAULT_APPEND
        With ``word_timestamps``, these characters are merged into the previous word.
    clip_timestamps : str or list of float, default "0"
        The parts of the audio to transcribe, as ``start,end,start,end,...`` in seconds (a
        comma-separated string or a list). A missing last end means the end of the audio.
    hallucination_silence_threshold : float or None, default None
        With ``word_timestamps``, skip silent stretches longer than this many seconds around
        a segment that looks like a hallucination.
    silence_padding : bool, default False
        Pad the last window with log-mel frames of real silence, as Hugging Face's feature
        extractor does, instead of openai-whisper's zeros (which the model hears as steady
        noise). nb-whisper was fine-tuned on Hugging Face features. Windows cut short by
        ``clip_timestamps`` keep the zeros.
    cache_limit_mb : float or None, default 1024
        Size limit in MB of MLX's cache of freed GPU buffers. It's process-wide and set on
        every call. Under MLX's own default the cache grows to ~33 GB on large models at
        beam 5, and decoding is 25-36% slower. None leaves the current limit.
    early_end_resume_s : float or None, default None
        When the model ends a window early (a lone timestamp, then end of text),
        openai-whisper skips the rest of the window. On conversational audio that often
        drops speech before a speaker turn. If set and more than this many seconds of the
        window are left, decoding resumes from that timestamp instead. None keeps
        openai-whisper's behaviour.
    long_form : {"sequential", "chunked"}, default "sequential"
        How audio longer than 30 s is decoded. ``"sequential"`` is openai-whisper's loop:
        each window starts where the last one ended, prompted with its text. ``"chunked"``
        decodes overlapping windows independently, in batches, and joins them where their
        texts agree, so far fewer words are skipped. In chunked mode timestamps are
        estimates, every window gets ``initial_prompt`` but none gets previous text, and
        ``clip_timestamps``, ``hallucination_silence_threshold`` and ``early_end_resume_s``
        must stay at their defaults.
    chunk_length_s : float, default 28.0
        Chunked mode: window length in seconds, at most 30.
    stride_length_s : float, default 10.0
        Chunked mode: overlap in seconds on each side of a window, so windows start
        ``chunk_length_s - 2 * stride_length_s`` apart. More overlap means more decoding,
        and more chances to recover audio a neighbouring window skipped.
    batch_size : int, default 4
        Chunked mode: number of windows decoded together. Memory grows with
        ``batch_size * beam_size``.
    **decode_options
        Passed to ``DecodingOptions``, unvalidated. The usual ones:

        - ``language``: language code, e.g. ``"no"``. None detects it from the first 30 s.
        - ``task``: ``"transcribe"`` (default) or ``"translate"`` (to English).
        - ``beam_size``: beams for beam search at temperature 0. None decodes greedily.
        - ``beam_scorer``: ``"openai"`` (default, openai-whisper's beam search) or ``"tf"``
          (transformers' ``_beam_search``). Used only with ``beam_size``.
        - ``patience``: beam search patience (openai scorer).
        - ``best_of``: samples drawn per window at temperatures above 0.
        - ``fp16``: run in float16 (default True); False runs in float32.

        ``prompt`` is ignored: each window's prompt comes from ``initial_prompt`` and
        ``condition_on_previous_text``. ``temperature`` comes from the parameter above.

    Returns
    -------
    dict
        - ``text``: the whole transcript.
        - ``segments``: a list of segment dicts with ``id``, ``seek``, ``start`` and ``end``
          (seconds), ``text``, ``tokens``, ``temperature``, ``avg_logprob``,
          ``compression_ratio`` and ``no_speech_prob``, plus ``words`` with
          ``word_timestamps`` (each word a dict with ``word``, ``start``, ``end`` and
          ``probability``). In chunked mode each segment also has ``chunk``, the index of
          the window it came from.
        - ``language``: the language code used, detected if not given.

    Raises
    ------
    pydantic.ValidationError
        An argument has the wrong type or is out of range (e.g. ``long_form="batched"``,
        ``batch_size=0``, ``chunk_length_s=40``). It subclasses ``ValueError``.
    ValueError
        ``clip_timestamps`` isn't numbers, chunked mode gets a sequential-only option,
        or ``stride_length_s`` leaves no hop between windows.

        Both are raised before the model is loaded.
    """
    args = {key: val for key, val in locals().items() if key not in {"decode_options"}}
    clips = clip_seconds(clip_timestamps)
    if long_form == "chunked":
        check_chunked(clips, **pick(args, check_chunked))
    if cache_limit_mb is not None:
        mx.set_cache_limit(int(cache_limit_mb * 1024 * 1024))

    dtype = mx.float16 if decode_options.get("fp16", True) else mx.float32
    model = get_model(path_or_hf_repo, dtype)

    mel = log_mel_spectrogram(
        audio,  # pyright: ignore[reportArgumentType]  (upstream takes mx.array too)
        n_mels=model.dims.n_mels,
        padding=N_SAMPLES,
    )
    content_frames = mel.shape[-2] - N_FRAMES

    language = decode_options.get("language")
    if language is None:
        language = detect_language(model, mel, dtype, verbose)
    decode_options = {k: v for k, v in decode_options.items() if k != "prompt"}
    decode_options["language"] = language

    task = decode_options.get("task", "transcribe")
    tokenizer = get_tokenizer(
        model.is_multilingual,
        num_languages=model.num_languages,
        language=language,
        task=task,
    )
    if word_timestamps and task == "translate":
        warnings.warn(
            "Word-level timestamps on translations may not be reliable.", stacklevel=2
        )

    initial_prompt_tokens = (
        tokenizer.encode(" " + initial_prompt.strip())
        if initial_prompt is not None
        else []
    )
    temperatures = temperature if isinstance(temperature, tuple) else (temperature,)

    with tqdm.tqdm(
        total=content_frames, unit="frames", disable=verbose is not False
    ) as pbar:
        if long_form == "chunked":
            segments = transcribe_chunked(
                model=model,
                tokenizer=tokenizer,
                mel=mel,
                content_frames=content_frames,
                dtype=dtype,
                decode_options=decode_options,
                temperatures=list(temperatures),
                initial_prompt_tokens=initial_prompt_tokens,
                progress=lambda frame: pbar.update(frame - pbar.n),
                **pick(args, transcribe_chunked),
            )
            _print_segments(segments, verbose)
            text_tokens = [
                t for s in segments for t in s["tokens"] if t < tokenizer.eot
            ]
            return {
                "text": tokenizer.decode(text_tokens),
                "segments": segments,
                "language": language,
            }

        def on_window(segments: list[Segment], window_seek: int, seek: int) -> None:
            _print_segments(segments, verbose)
            pbar.update(min(content_frames, seek) - window_seek)

        ctx = Context.model_construct(
            model=model,
            tokenizer=tokenizer,
            mel=mel,
            content_frames=content_frames,
            dtype=dtype,
            decode_options=decode_options,
            temperatures=temperatures,
            thresholds=Thresholds(**pick(args, Thresholds)),
            **pick(args, Context),
        )
        state = transcribe_sequential(ctx, initial_prompt_tokens, clips, on_window)

    return {
        "text": tokenizer.decode(state.tokens[len(initial_prompt_tokens) :]),
        "segments": [seg.to_dict() for seg in state.segments],
        "language": language,
    }
