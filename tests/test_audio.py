"""Audio file decoding with PyAV: what upstream's ``ffmpeg`` subprocess returned.

The files are encoded here with PyAV. The comparison with the ffmpeg CLI runs the binary
from imageio-ffmpeg (in the test dependency group), so it needs no ffmpeg install.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

import av
import numpy as np
import pytest
from av.stream import Disposition
from mlx_whisper.audio import load_audio as load_audio_with_ffmpeg_cli

from mlx_beamwhisper.audio import SAMPLE_RATE, load_audio


if TYPE_CHECKING:
    from pathlib import Path


SECONDS = 3


def tone(rate: int, *freqs: float) -> np.ndarray:
    """One channel per frequency: a sine at amplitude 0.5, ``SECONDS`` long."""
    t = np.arange(SECONDS * rate) / rate
    return np.stack([0.5 * np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)


def write(
    path: Path, codec: str, rate: int, *signals: np.ndarray, default: int | None = None
) -> Path:
    """Encode each signal (channels, samples) as an audio stream of ``path``, whose suffix
    picks the container. ``default`` is the index of the stream marked as the default."""
    with av.open(str(path), "w") as container:
        streams = []
        for i, signal in enumerate(signals):
            layout = {1: "mono", 2: "stereo", 6: "5.1"}[len(signal)]
            stream = container.add_stream(codec, rate=rate, layout=layout)
            stream.disposition = Disposition.default.value if i == default else 0
            frame = av.AudioFrame.from_ndarray(signal, format="fltp", layout=layout)
            frame.sample_rate = rate
            streams.append((stream, frame))
        for stream, frame in streams:
            for packet in [*stream.encode(frame), *stream.encode(None)]:
                container.mux(packet)
    return path


def peak_hz(audio: np.ndarray) -> float:
    return float(np.argmax(np.abs(np.fft.rfft(audio))) * SAMPLE_RATE / len(audio))


def test_downmixes_and_resamples(tmp_path):
    path = write(tmp_path / "a.flac", "flac", 44_100, tone(44_100, 440, 440))

    audio = np.array(load_audio(str(path)))

    assert audio.dtype == np.float32
    assert audio.shape == (SECONDS * SAMPLE_RATE,)
    # Away from the edges, where the resampling filter rings, it's the same 440 Hz tone.
    inner = slice(100, -100)
    np.testing.assert_allclose(
        audio[inner], tone(SAMPLE_RATE, 440)[0][inner], atol=1e-3
    )


def test_reads_paths_and_file_objects(tmp_path):
    path = write(tmp_path / "a.wav", "pcm_s16le", SAMPLE_RATE, tone(SAMPLE_RATE, 440))
    expected = np.array(load_audio(str(path)))

    with path.open("rb") as fh:
        np.testing.assert_array_equal(np.array(load_audio(fh)), expected)
    np.testing.assert_array_equal(np.array(load_audio(path)), expected)


def test_reads_stdin_pipe(tmp_path):
    path = write(tmp_path / "a.mp3", "libmp3lame", 44_100, tone(44_100, 440, 1000))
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
    mono = write(tmp_path / "mono.adts", "aac", 44_100, tone(44_100, 440))
    stereo = write(tmp_path / "stereo.adts", "aac", 44_100, tone(44_100, 440, 440))
    both = tmp_path / "both.aac"
    both.write_bytes(mono.read_bytes() + stereo.read_bytes())

    audio = np.array(load_audio(str(both)))

    # Raw AAC keeps the encoder's padding, about 40 ms per stream.
    assert 2 * SECONDS * SAMPLE_RATE <= audio.size < (2 * SECONDS + 0.2) * SAMPLE_RATE


@pytest.mark.parametrize(
    ("name", "default", "freqs", "expected_hz"),
    [
        # No default stream (MPEG-TS has none): the one with the most channels.
        # PyAV's streams.best() would take the first, as their bitrates tie.
        ("most-channels.ts", None, [(440,), (1000, 1000)], 1000),
        ("tie.ts", None, [(440, 440), (1000, 1000)], 440),  # then the first
        ("default.mkv", 0, [(440,), (1000, 1000)], 440),  # the default, whatever else
    ],
)
def test_picks_the_stream_the_ffmpeg_cli_picks(
    tmp_path, name, default, freqs, expected_hz
):
    tracks = [tone(48_000, *f) for f in freqs]
    path = write(tmp_path / name, "mp2", 48_000, *tracks, default=default)

    assert peak_hz(np.array(load_audio(str(path)))) == pytest.approx(expected_hz, abs=1)


@pytest.mark.parametrize("name", ["missing.wav", "not-audio.wav"])
def test_unreadable_file_raises(tmp_path, name):
    (tmp_path / "not-audio.wav").write_text("hello")

    with pytest.raises(RuntimeError, match="Failed to load audio"):
        load_audio(str(tmp_path / name))


@pytest.fixture
def ffmpeg_cli(tmp_path, monkeypatch):
    """imageio-ffmpeg's binary first on PATH, as ``ffmpeg``: the name upstream runs."""
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ffmpeg").symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.usefixtures("ffmpeg_cli")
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
        ("stereo.opus", "libopus", tone(48_000, 440, 1000), 48_000),
        # 5.1 checks the downmix: FFmpeg weights centre, surround and LFE channels.
        ("surround.flac", "flac", tone(48_000, 440, 550, 660, 50, 880, 990), 48_000),
    ],
)
def test_matches_ffmpeg_cli(tmp_path, name, codec, signal, rate):
    path = str(write(tmp_path / name, codec, rate, signal))

    expected = np.array(load_audio_with_ffmpeg_cli(path))
    audio = np.array(load_audio(path))

    assert audio.shape == expected.shape
    np.testing.assert_allclose(audio, expected, rtol=0, atol=1 / 32768)  # within 1 LSB
