"""Chunked long-form transcription: overlapping windows decoded in batches, stitched by text.

The sequential (openai-whisper) loop trusts "lone timestamp + end-of-text" as *no speech after
this point* and jumps past the rest of the 30 s window. On conversational audio the model often
ends a window early right before a speaker turn, so that audio is never transcribed. Chunked mode
decodes overlapping windows independently (no previous-text prompt, which is what makes them
batchable), so audio one window gave up on is decoded again by its neighbours.

Merging (``stitch``): chunks are taken in order. Each new chunk's words are aligned with the
tail of the transcript so far (the audio they share); at the longest run of agreeing words the
two are joined: before that point the transcript so far is kept, after it the new chunk's
words are used, plus any run of words only the old tail has (audio the new chunk skipped).
Chunks that agree nowhere are appended by time.
A time-only merge loses words on continuous speech, where chunks split sentences into segments
differently, and keeps duplicates whenever two chunks disagree on timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import cached_property
from itertools import groupby
from operator import attrgetter
from typing import TYPE_CHECKING, Any, NamedTuple

import mlx.core as mx
import numpy as np
from mlx_whisper.audio import FRAMES_PER_SECOND, HOP_LENGTH, N_FRAMES, SAMPLE_RATE
from mlx_whisper.timing import add_word_timestamps

from .decoding import DecodingOptions, DecodingResult


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


# shortest run of agreeing words that may anchor a join between two chunks
MIN_ANCHOR_WORDS = 3
# the transcript tail compared with a new chunk starts this many seconds before the chunk
STITCH_LEAD_S = 2.0
# a blank-suppressed retry of a collapsed window is kept only at or above this avg logprob
# (lia_mid: recovered speech -0.35..-0.37, hallucination on pure silence -1.03)
RETRY_MIN_LOGPROB = -0.7
# word alignment window starts this many seconds before a run's first segment timestamp
ALIGN_LEAD_S = 0.5


@dataclass
class Candidate:
    """A complete segment decoded by one chunk (or, after stitching, a run of its words)."""

    chunk: int
    start: float  # absolute seconds
    end: float
    tokens: list[int]  # text tokens (timestamp tokens are ignored)
    words: list = field(default_factory=list)  # word timestamps, filled in later


class Word(NamedTuple):
    key: str  # comparison key: lower-cased, punctuation stripped (or the punctuation itself)
    tokens: list[int]
    start: float  # estimated: the segment's duration spread over its words by length
    end: float
    source: tuple[int, int]  # (chunk, candidate index), to rebuild segments


def plan_chunks(
    content_frames: int, chunk_frames: int, stride_frames: int
) -> list[tuple[int, int]]:
    """(start, end) mel frames of each chunk.

    transformers semantics: ``stride_frames`` is the overlap on *each* side, so consecutive
    chunks start ``chunk_frames - 2 * stride_frames`` apart. The last chunk ends at the audio end.
    """
    hop = chunk_frames - 2 * stride_frames
    if hop <= 0:
        raise ValueError("chunk_length_s must be larger than 2 * stride_length_s")
    chunks = []
    start = 0
    while True:
        end = min(start + chunk_frames, content_frames)
        chunks.append((start, end))
        if end >= content_frames:
            return chunks
        start += hop


def parse_segments(
    tokens: Sequence[int],
    timestamp_begin: int,
    time_offset: float,
    window_s: float,
    time_precision: float,
    *,
    keep_unfinished: bool,
) -> list[tuple[float, float, list[int]]]:
    """Split one window's tokens into (start, end, tokens) segments, absolute seconds.

    Same slicing as openai-whisper's transcribe loop. A trailing segment without a closing
    timestamp was cut by the window edge: it is dropped unless ``keep_unfinished`` (the last
    chunk, where nothing else will decode that audio).
    """
    tokens = list(tokens)
    if not tokens:
        return []
    is_ts = np.array(tokens) >= timestamp_begin
    single_ending = is_ts[-2:].tolist() == [False, True]
    consecutive = (np.where(is_ts[:-1] & is_ts[1:])[0] + 1).tolist()

    def ts(tok: int) -> float:
        return time_offset + (tok - timestamp_begin) * time_precision

    if not consecutive:
        # no closed pair: one segment, ending at the last timestamp if it has one
        stamps = [t for t in tokens if t >= timestamp_begin]
        start = ts(stamps[0]) if tokens[0] >= timestamp_begin else time_offset
        end = (
            ts(stamps[-1])
            if stamps and stamps[-1] != timestamp_begin
            else time_offset + window_s
        )
        complete = bool(stamps) and tokens[-1] >= timestamp_begin
        return [(start, end, tokens)] if complete or keep_unfinished else []

    slices = consecutive + ([len(tokens)] if single_ending else [])
    out, last = [], 0
    for cur in slices:
        seg = tokens[last:cur]
        start = ts(seg[0]) if seg[0] >= timestamp_begin else time_offset
        out.append((start, ts(seg[-1]), seg))
        last = cur
    if not single_ending and last < len(tokens) and keep_unfinished:
        tail = tokens[last:]
        out.append((ts(tokens[last - 1]), time_offset + window_s, tail))
    return out


def _key(word: str) -> str:
    stripped = "".join(ch for ch in word.lower() if ch.isalnum())
    return stripped or word.strip()


def _is_word(key: str) -> bool:
    return any(ch.isalnum() for ch in key)


def words_of(cands: list[Candidate], chunk: int, tokenizer) -> list[Word]:
    """One chunk's words in time order, with times spread over each segment by word length."""
    out: list[Word] = []
    for ci, c in sorted(enumerate(cands), key=lambda x: x[1].start):
        words, groups = tokenizer.split_to_word_tokens(
            _text_tokens(c.tokens, tokenizer)
        )
        lens = [max(len(w.strip()), 1) for w in words]
        total, t = sum(lens), c.start
        for w, g, n in zip(words, groups, lens, strict=True):
            d = (c.end - c.start) * n / total
            out.append(Word(_key(w), list(g), t, t + d, (chunk, ci)))
            t += d
    return out


def merge_tails(old: list[Word], new: list[Word]) -> list[Word]:
    """Union of two transcripts of the same audio: the new one where they agree or differ,
    plus runs of words only the old one has."""
    sm = SequenceMatcher(
        None, [w.key for w in old], [w.key for w in new], autojunk=False
    )
    out: list[Word] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        out += old[i1:i2] if op == "delete" else new[j1:j2]
    return out


def stitch(cands: list[Candidate], tokenizer) -> list[Candidate]:
    """Join the chunks' candidates into one transcript (see module docstring).

    Returns time-ordered segments, each a run of consecutive words from one candidate.
    """
    by_chunk: dict = {}
    for c in cands:
        by_chunk.setdefault(c.chunk, []).append(c)
    out: list[Word] = []
    for k in sorted(by_chunk):
        new = words_of(by_chunk[k], k, tokenizer)
        if not new:
            continue
        if not out:
            out = new
            continue
        chunk_start = min(c.start for c in by_chunk[k])
        tail = next(
            (i for i, w in enumerate(out) if w.end > chunk_start - STITCH_LEAD_S),
            len(out),
        )
        # anchor on real words only: punctuation agrees too easily
        old_idx = [i for i in range(tail, len(out)) if _is_word(out[i].key)]
        new_idx = [j for j, w in enumerate(new) if _is_word(w.key)]
        blocks = [
            m
            for m in SequenceMatcher(
                None,
                [out[i].key for i in old_idx],
                [new[j].key for j in new_idx],
                autojunk=False,
            ).get_matching_blocks()
            if m.size >= MIN_ANCHOR_WORDS
        ]
        if (
            not blocks
        ):  # nothing in common: append what lies after the transcript so far
            end = out[-1].end
            out += [w for w in new if w.start >= end - 0.2]
            continue
        m = max(blocks, key=lambda m: m.size)
        i, j = old_idx[m.a + m.size // 2], new_idx[m.b + m.size // 2]
        # Before the anchor the transcript so far is kept. Filling its silences with the new
        # chunk's earlier words was tried: with word times estimated from segment timestamps it
        # added more duplicates than it recovered words, at every gap threshold from 1 s to 10 s.
        out = out[:i] + merge_tails(out[i:], new[j:])

    segments: list[Candidate] = []
    run: list[Word] = []
    for w in [*out, None]:
        if run and (w is None or w.source != run[-1].source):
            segments.append(
                Candidate(
                    run[0].source[0],
                    run[0].start,
                    run[-1].end,
                    [t for x in run for t in x.tokens],
                )
            )
            run = []
        if w is not None:
            run.append(w)
    return segments


def _text_tokens(tokens: list[int], tokenizer) -> list[int]:
    return [t for t in tokens if t < tokenizer.eot]


def _chunk_frames(chunk_length_s: float, stride_length_s: float) -> tuple[int, int]:
    chunk_frames = round(chunk_length_s * FRAMES_PER_SECOND)
    stride_frames = round(stride_length_s * FRAMES_PER_SECOND)
    if not 0 < chunk_frames <= N_FRAMES:
        raise ValueError(
            f"chunk_length_s must be in (0, {N_FRAMES / FRAMES_PER_SECOND:g}]"
        )
    if stride_frames < 0:
        raise ValueError("stride_length_s must be >= 0")
    return chunk_frames, stride_frames


@dataclass(frozen=True)
class ChunkJob:
    """One chunked transcription: what stays fixed, and its steps (see ``transcribe_chunked``).

    ``mel`` is the full log-mel with N_FRAMES of trailing padding (frames past
    ``content_frames`` are real silence, used to pad short chunks when ``silence_padding``).
    """

    model: Any
    tokenizer: Any
    mel: mx.array
    content_frames: int
    dtype: Any
    chunks: list[tuple[int, int]]  # (start, end) mel frames, from plan_chunks
    decode_options: dict
    temperatures: Sequence[float]
    compression_ratio_threshold: float | None
    logprob_threshold: float | None
    no_speech_threshold: float | None
    initial_prompt_tokens: list[int]
    prepend_punctuations: str
    append_punctuations: str
    silence_padding: bool
    batch_size: int

    @property
    def time_precision(self) -> float:
        input_stride = N_FRAMES // self.model.dims.n_audio_ctx
        return input_stride * HOP_LENGTH / SAMPLE_RATE

    @cached_property
    def silence(self) -> mx.array:
        return self.mel[self.content_frames : self.content_frames + N_FRAMES]

    def window(self, start: int, end: int) -> mx.array:
        seg = self.mel[start:end]
        pad = N_FRAMES - (end - start)
        if pad:
            fill = (
                self.silence[:pad]
                if self.silence_padding
                else mx.zeros((pad, seg.shape[-1]), seg.dtype)
            )
            seg = mx.concatenate([seg, fill], axis=0)
        return seg.astype(self.dtype)

    def options(self, t: float, retry_blank: bool = False) -> DecodingOptions:
        # Chunk windows start mid-speech by construction. With a first-timestamp limit the
        # model is forced to open at ~0 s and then collapses to "<0.00> ' ' <end>" (an empty
        # segment) instead of starting at the first clean word, so the limit is lifted here;
        # the partial words before that are covered by the previous chunk's overlap.
        kw = {
            **self.decode_options,
            "prompt": self.initial_prompt_tokens or None,
            "max_initial_timestamp": None,
        }
        if t > 0:
            for k in ("beam_size", "patience", "beam_scorer"):
                kw.pop(k, None)
        else:
            kw.pop("best_of", None)
        return DecodingOptions(
            **kw, temperature=t, suppress_blank_after_timestamp=retry_blank
        )

    def needs_fallback(self, r: DecodingResult) -> bool:
        if (
            self.no_speech_threshold is not None
            and r.no_speech_prob > self.no_speech_threshold
        ):
            return False  # silence
        return (
            self.compression_ratio_threshold is not None
            and r.compression_ratio > self.compression_ratio_threshold
        ) or (
            self.logprob_threshold is not None
            and r.avg_logprob < self.logprob_threshold
        )

    def is_silent(self, r: DecodingResult) -> bool:
        return (
            self.no_speech_threshold is not None
            and r.no_speech_prob > self.no_speech_threshold
            and (
                self.logprob_threshold is None
                or r.avg_logprob <= self.logprob_threshold
            )
        )

    def decode(self, progress: Callable[[int], object] | None) -> list[DecodingResult]:
        """Every chunk in batches at the first temperature, falling back per chunk."""
        results: list[DecodingResult] = []
        for b in range(0, len(self.chunks), self.batch_size):
            batch = self.chunks[b : b + self.batch_size]
            mels = mx.stack([self.window(s, e) for s, e in batch])
            out = self.model.decode(mels, self.options(self.temperatures[0]))
            results += [
                self.fall_back(r, chunk) for r, chunk in zip(out, batch, strict=True)
            ]
            if progress:
                progress(batch[-1][1])
        return results

    def fall_back(self, r: DecodingResult, chunk: tuple[int, int]) -> DecodingResult:
        for t in self.temperatures[1:]:
            if not self.needs_fallback(r):
                break
            r = self.model.decode(self.window(*chunk), self.options(t))
        return r

    def retry_collapsed(self, results: list[DecodingResult]) -> None:
        """Decode windows that collapsed to an empty "<0.00> ' ' <t>" again with the bare space
        blocked, in place.

        nb-whisper's no-speech probability is ~0 even on pure silence, so it can't tell a
        collapse from silence; a retry is kept only if it is confident (silence hallucinates at
        ~-1.0).
        """
        empty = [i for i, r in enumerate(results) if not r.text.strip()]
        for b in range(0, len(empty), self.batch_size):
            idx = empty[b : b + self.batch_size]
            out = self.model.decode(
                mx.stack([self.window(*self.chunks[i]) for i in idx]),
                self.options(self.temperatures[0], retry_blank=True),
            )
            for i, r in zip(idx, out, strict=True):
                if r.text.strip() and r.avg_logprob >= RETRY_MIN_LOGPROB:
                    results[i] = r

    def candidates(self, results: list[DecodingResult]) -> list[Candidate]:
        """The complete, non-blank segments of every chunk that isn't silent."""
        tokenizer, last = self.tokenizer, len(self.chunks) - 1
        cands: list[Candidate] = []
        for ci, ((start, end), r) in enumerate(zip(self.chunks, results, strict=True)):
            if self.is_silent(r):
                continue
            segments = parse_segments(
                r.tokens,
                tokenizer.timestamp_begin,
                start / FRAMES_PER_SECOND,
                (end - start) / FRAMES_PER_SECOND,
                self.time_precision,
                keep_unfinished=ci == last,
            )
            for s, seg_end, toks in segments:
                e = min(seg_end, end / FRAMES_PER_SECOND)
                if (
                    e <= s
                    or not tokenizer.decode(_text_tokens(toks, tokenizer)).strip()
                ):
                    continue
                cands.append(Candidate(ci, s, e, _text_tokens(toks, tokenizer)))
        return cands

    def align_words(
        self, picked: list[Candidate], results: list[DecodingResult]
    ) -> None:
        """Word timestamps for each run of consecutive segments from the same chunk, in place."""
        last_speech = 0.0
        for _, group in groupby(picked, key=attrgetter("chunk")):
            run = list(group)
            chunk_start, end = self.chunks[run[0].chunk]
            # Align against audio starting just before the run's first timestamp: DTW assumes
            # the text starts at the window start, so a run taken from the middle of a chunk
            # would otherwise have its first word stretched back to the chunk start.
            start = max(
                chunk_start, round((run[0].start - ALIGN_LEAD_S) * FRAMES_PER_SECOND)
            )
            segs = [_segment(c, start, results[c.chunk], self.tokenizer) for c in run]
            add_word_timestamps(
                segments=segs,
                model=self.model,
                tokenizer=self.tokenizer,
                mel=self.window(start, end),
                num_frames=end - start,
                prepend_punctuations=self.prepend_punctuations,
                append_punctuations=self.append_punctuations,
                last_speech_timestamp=last_speech,
            )
            for c, sg in zip(run, segs, strict=True):
                c.start, c.end, c.words = sg["start"], sg["end"], sg["words"]
            ends = [w["end"] for sg in segs for w in sg["words"]]
            if ends:
                last_speech = ends[-1]


def transcribe_chunked(
    *,
    model,
    tokenizer,
    mel: mx.array,
    content_frames: int,
    dtype: mx.Dtype,
    decode_options: dict,
    temperatures: Sequence[float],
    compression_ratio_threshold: float | None,
    logprob_threshold: float | None,
    no_speech_threshold: float | None,
    initial_prompt_tokens: list[int],
    word_timestamps: bool,
    prepend_punctuations: str,
    append_punctuations: str,
    silence_padding: bool,
    chunk_length_s: float,
    stride_length_s: float,
    batch_size: int,
    progress: Callable[[int], object] | None = None,
) -> list[dict]:
    """Decode overlapping chunks in batches and merge them. Returns openai-style segments.

    ``mel`` is the full log-mel with N_FRAMES of trailing padding (frames past
    ``content_frames`` are real silence, used to pad short chunks when ``silence_padding``).
    """
    job = ChunkJob(
        model=model,
        tokenizer=tokenizer,
        mel=mel,
        content_frames=content_frames,
        dtype=dtype,
        chunks=plan_chunks(
            content_frames, *_chunk_frames(chunk_length_s, stride_length_s)
        ),
        decode_options=decode_options,
        temperatures=temperatures,
        compression_ratio_threshold=compression_ratio_threshold,
        logprob_threshold=logprob_threshold,
        no_speech_threshold=no_speech_threshold,
        initial_prompt_tokens=initial_prompt_tokens,
        prepend_punctuations=prepend_punctuations,
        append_punctuations=append_punctuations,
        silence_padding=silence_padding,
        batch_size=batch_size,
    )
    results = job.decode(progress)
    job.retry_collapsed(results)
    picked = stitch(job.candidates(results), tokenizer)
    if word_timestamps:
        job.align_words(picked, results)

    segments = []
    for c in picked:
        seg = _segment(c, job.chunks[c.chunk][0], results[c.chunk], tokenizer)
        if word_timestamps:
            seg["words"] = c.words
        segments.append({"id": len(segments), **seg})
    return segments


def _segment(c: Candidate, seek: int, r: DecodingResult, tokenizer) -> dict:
    return {
        "seek": seek,
        "start": round(c.start, 3),
        "end": round(c.end, 3),
        "text": tokenizer.decode(_text_tokens(c.tokens, tokenizer)),
        "tokens": list(c.tokens),
        "temperature": r.temperature,
        "avg_logprob": r.avg_logprob,
        "compression_ratio": r.compression_ratio,
        "no_speech_prob": r.no_speech_prob,
        "chunk": c.chunk,
    }
