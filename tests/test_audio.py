"""Audio file decoding with PyAV: what upstream's ``ffmpeg`` subprocess returned.

The files are encoded here with PyAV. The comparison with the ffmpeg CLI runs only where
``ffmpeg`` is on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import av
import numpy as np
import pytest
from mlx_whisper.audio import load_audio as load_audio_with_ffmpeg_cli

from mlx_beamwhisper.audio import SAMPLE_RATE, load_audio


if TYPE_CHECKING:
    from pathlib import Path


SECONDS = 3


def tone(rate: int, *freqs: float) -> np.ndarray:
    """One channel per frequency: a sine at amplitude 0.5, ``SECONDS`` long."""
    t = np.arange(SECONDS * rate) / rate
    return np.stack([0.5 * np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)


def write(path: Path, codec: str, signal: np.ndarray, rate: int) -> Path:
    """Encode ``signal`` (channels, samples) to ``path``. The suffix picks the container."""
    layout = {1: "mono", 2: "stereo"}[len(signal)]
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=rate, layout=layout)
        frame = av.AudioFrame.from_ndarray(signal, format="fltp", layout=layout)
        frame.sample_rate = rate
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)
    return path


def test_downmixes_and_resamples(tmp_path):
    path = write(tmp_path / "a.flac", "flac", tone(44_100, 440, 440), 44_100)

    audio = np.array(load_audio(str(path)))

    assert audio.dtype == np.float32
    assert audio.shape == (SECONDS * SAMPLE_RATE,)
    # Away from the edges, where the resampling filter rings, it's the same 440 Hz tone.
    inner = slice(100, -100)
    np.testing.assert_allclose(
        audio[inner], tone(SAMPLE_RATE, 440)[0][inner], atol=1e-3
    )


def test_reads_paths_and_file_objects(tmp_path):
    path = write(tmp_path / "a.wav", "pcm_s16le", tone(SAMPLE_RATE, 440), SAMPLE_RATE)
    expected = np.array(load_audio(str(path)))

    with path.open("rb") as fh:
        np.testing.assert_array_equal(np.array(load_audio(fh)), expected)
    np.testing.assert_array_equal(np.array(load_audio(path)), expected)


def test_reads_stdin_pipe(tmp_path):
    path = write(tmp_path / "a.mp3", "libmp3lame", tone(44_100, 440, 1000), 44_100)
    code = "from mlx_beamwhisper.audio import load_audio; print(load_audio(from_stdin=True).size)"

    out = subprocess.run(
        [sys.executable, "-c", code],
        input=path.read_bytes(),
        capture_output=True,
        check=True,
    )

    # Through a pipe ffmpeg can't seek to MP3's gapless info, so the encoder padding stays.
    assert int(out.stdout) >= SECONDS * SAMPLE_RATE


def test_stream_changing_channel_count(tmp_path):
    """Raw AAC (ADTS) concatenates: a mono then a stereo stream, read as one file. One
    resampler would refuse the stereo frames."""
    mono = write(tmp_path / "mono.adts", "aac", tone(44_100, 440), 44_100)
    stereo = write(tmp_path / "stereo.adts", "aac", tone(44_100, 440, 440), 44_100)
    both = tmp_path / "both.aac"
    both.write_bytes(mono.read_bytes() + stereo.read_bytes())

    audio = np.array(load_audio(str(both)))

    # Raw AAC keeps the encoder's padding, about 40 ms per stream.
    assert 2 * SECONDS * SAMPLE_RATE <= audio.size < (2 * SECONDS + 0.2) * SAMPLE_RATE


@pytest.mark.parametrize("name", ["missing.wav", "not-audio.wav"])
def test_unreadable_file_raises(tmp_path, name):
    (tmp_path / "not-audio.wav").write_text("hello")

    with pytest.raises(RuntimeError, match="Failed to load audio"):
        load_audio(str(tmp_path / name))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
@pytest.mark.parametrize(
    ("name", "codec", "signal", "rate"),
    [
        ("stereo.wav", "pcm_s16le", tone(44_100, 440, 1000), 44_100),
        (
            "mono-16k.wav",
            "pcm_s16le",
            tone(SAMPLE_RATE, 440),
            SAMPLE_RATE,
        ),  # passthrough
        ("stereo.flac", "flac", tone(48_000, 440, 1000), 48_000),
        ("stereo.mp3", "libmp3lame", tone(44_100, 440, 1000), 44_100),
    ],
)
def test_matches_ffmpeg_cli(tmp_path, name, codec, signal, rate):
    path = str(write(tmp_path / name, codec, signal, rate))

    expected = np.array(load_audio_with_ffmpeg_cli(path))
    audio = np.array(load_audio(path))

    assert audio.shape == expected.shape
    np.testing.assert_allclose(audio, expected, rtol=0, atol=1 / 32768)  # within 1 LSB
