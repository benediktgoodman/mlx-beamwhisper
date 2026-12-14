"""Upstream mlx-whisper's audio module, with files decoded by PyAV instead of the ``ffmpeg``
binary. PyAV's wheels bundle FFmpeg's libraries, so nothing has to be installed separately.

``load_audio`` and ``log_mel_spectrogram`` keep upstream's signatures. The rest is
re-exported unchanged.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import av
import mlx.core as mx
import numpy as np
from av.error import FFmpegError, InvalidDataError
from av.stream import Disposition
from mlx_whisper import audio as _upstream
from mlx_whisper.audio import (  # noqa: F401  (re-exported, unchanged upstream)
    CHUNK_LENGTH,
    FRAMES_PER_SECOND,
    HOP_LENGTH,
    N_FFT,
    N_FRAMES,
    N_SAMPLES,
    N_SAMPLES_PER_TOKEN,
    SAMPLE_RATE,
    TOKENS_PER_SECOND,
    hanning,
    mel_filters,
    pad_or_trim,
    stft,
)


if TYPE_CHECKING:
    from collections.abc import Iterator
    from os import PathLike
    from typing import BinaryIO

    from av.audio.frame import AudioFrame
    from av.audio.stream import AudioStream
    from av.container import InputContainer


def load_audio(
    file: str | PathLike[str] | BinaryIO | None = None,
    sr: int = SAMPLE_RATE,
    from_stdin: bool = False,
) -> mx.array:
    """Decode an audio file to a mono float32 waveform at ``sr`` Hz.

    Matches upstream, which runs ``ffmpeg -i file -ac 1 -ar sr -f s16le``: the audio stream
    the ffmpeg CLI would pick is downmixed to mono and resampled to 16-bit samples, then
    scaled to [-1, 1). Packets that fail to decode are skipped, as the ffmpeg CLI skips them.

    Parameters
    ----------
    file : str or PathLike or binary file object, optional
        The audio (or video) file to decode.
    sr : int, default SAMPLE_RATE (16000)
        Sample rate of the returned waveform.
    from_stdin : bool, default False
        Read the file from standard input instead of ``file``.

    Returns
    -------
    mx.array
        1-D float32 waveform.

    Raises
    ------
    RuntimeError
        If the file can't be opened or has no audio stream.
    """
    source = sys.stdin.buffer if from_stdin else file
    if source is None:
        raise TypeError("load_audio() needs a file, or from_stdin=True")

    chunks: list[np.ndarray] = []
    try:
        with av.open(source, "r") as container:
            stream = _cli_stream(container)
            if stream is None:
                raise RuntimeError(
                    f"Failed to load audio: no audio stream in {source!r}"
                )
            resampler: av.AudioResampler | None = None
            input_format = None
            for frame in _decode(container, stream):
                # A resampler takes one input format, and a few streams change theirs
                # midway (raw AAC or MP3 joined from mono and stereo parts): flush, then
                # start anew.
                fmt = (frame.format.name, frame.layout.name, frame.sample_rate)
                if resampler is None or fmt != input_format:
                    if resampler is not None:
                        chunks += _resample(resampler, None)
                    resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
                    input_format = fmt
                chunks += _resample(resampler, frame)
            if resampler is not None:
                chunks += _resample(resampler, None)
    except FFmpegError as e:
        raise RuntimeError(f"Failed to load audio: {e}") from e

    samples = np.concatenate(chunks) if chunks else np.zeros(0, np.int16)
    return mx.array(samples).astype(mx.float32) / 32768.0


def _cli_stream(container: InputContainer) -> AudioStream | None:
    """The audio stream the ffmpeg CLI picks: the one marked default, else the one with the
    most channels, the first on a tie (``map_auto_audio`` in FFmpeg's fftools). PyAV's
    ``streams.best`` differs: without a default it picks by bitrate."""
    return max(
        container.streams.audio,
        key=lambda s: (
            bool(s.disposition & Disposition.default),
            s.codec_context.layout.nb_channels,
        ),
        default=None,
    )


def _decode(container: InputContainer, stream: AudioStream) -> Iterator[AudioFrame]:
    """The stream's frames, skipping packets that fail to decode as the ffmpeg CLI does."""
    for packet in container.demux(stream):
        try:
            yield from stream.decode(packet)
        except InvalidDataError:
            continue


def _resample(
    resampler: av.AudioResampler, frame: AudioFrame | None
) -> list[np.ndarray]:
    """``frame`` converted, or the resampler flushed if ``frame`` is None, as int16 arrays."""
    # A passthrough resampler (input already s16 mono at sr) returns [None] on flush.
    return [
        out.to_ndarray().reshape(-1)
        for out in resampler.resample(frame)
        if out is not None
    ]


def log_mel_spectrogram(
    audio: str | np.ndarray | mx.array, n_mels: int = 80, padding: int = 0
) -> mx.array:
    """Upstream's ``log_mel_spectrogram``, with a path decoded by :func:`load_audio`."""
    if isinstance(audio, str):
        audio = load_audio(audio)
    return _upstream.log_mel_spectrogram(audio, n_mels, padding)  # pyright: ignore[reportArgumentType]  (upstream takes mx.array too)
