"""transcribe: argument validation, the seek and segment steps on canned tokens, and whole
transcriptions on the tiny random-weight model (no real model)."""

import importlib
import inspect
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_whisper.tokenizer import get_tokenizer
from pydantic import ValidationError


# the module itself: the package re-exports the function under the module's name
tm = importlib.import_module("mlx_beamwhisper.transcribe")

TB = 50365  # <|0.00|>
P = 0.02


def ts(seconds: float) -> int:
    return TB + round(seconds / P)


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer(True, num_languages=100, language="no", task="transcribe")


def result(tokens=(), **kw):
    fields = {
        "temperature": 0.0,
        "avg_logprob": -0.2,
        "compression_ratio": 1.5,
        "no_speech_prob": 0.1,
    }
    return SimpleNamespace(tokens=list(tokens), **{**fields, **kw})


def window(seek=0, size=3000):
    return tm.Window.model_construct(seek=seek, size=size, mel=mx.zeros((1, 1)))


def read(tokens):
    """A Decoded with nb-whisper-large's geometry: 2 mel frames per timestamp step."""
    return tm.Decoded.read(result(tokens), TB, 2)


# ---------------------------------------------------------------- validation


class _ReachedError(Exception):
    pass


@pytest.fixture
def no_model(monkeypatch):
    seen = {}

    def get_model(path, dtype):
        seen["dtype"] = dtype
        raise _ReachedError

    monkeypatch.setattr(tm, "get_model", get_model)
    return seen


@pytest.mark.parametrize(
    "audio", ["x.wav", np.zeros(16_000, dtype=np.float32), mx.zeros(16_000)]
)
def test_audio_types_pass(no_model, audio):
    with pytest.raises(_ReachedError):
        tm.transcribe(audio, long_form="chunked", temperature=[0.0, 0.2])


def test_decode_options_pass_through(no_model):
    with pytest.raises(_ReachedError):
        tm.transcribe("x.wav", beam_size=5, beam_scorer="tf", fp16=False)
    assert no_model["dtype"] == mx.float32


BAD_ARGUMENTS = [
    {"long_form": "batched"},
    {"cache_limit_mb": -1},
    {"early_end_resume_s": -1},
    {"temperature": "hot"},
    {"temperature": [0.0, "x"]},
    {"compression_ratio_threshold": "x"},
    {"logprob_threshold": "x"},
    {"no_speech_threshold": "x"},
    {"word_timestamps": "maybe"},
    {"prepend_punctuations": 1},
    {"condition_on_previous_text": "maybe"},
    {"verbose": "loud"},
    {"path_or_hf_repo": 3},
    {"silence_padding": "x"},
    {"initial_prompt": 3},
    # every argument is validated whatever the mode
    {"batch_size": 0},
    {"chunk_length_s": 40},
    {"long_form": "chunked", "batch_size": 0},
    {"long_form": "chunked", "stride_length_s": -1},
    {"long_form": "chunked", "condition_on_previous_text": "maybe"},
    {"compression_ratio_threshold": "x", "word_timestamps": "maybe", "batch_size": 0},
    {"audio": [0.0, 1.0]},
]


@pytest.mark.parametrize("kwargs", BAD_ARGUMENTS, ids=str)
def test_bad_arguments_raise_before_loading(no_model, kwargs):
    kwargs = dict(kwargs)
    audio = kwargs.pop("audio", "x.wav")
    with pytest.raises(ValidationError) as e:
        tm.transcribe(audio, **kwargs)
    assert e.value.title == "transcribe"


@pytest.mark.parametrize(
    "kwargs, names",
    [
        (
            {"clip_timestamps": "5,10", "early_end_resume_s": 3},
            "clip_timestamps, early_end_resume_s",
        ),
        ({"hallucination_silence_threshold": 2.0}, "hallucination_silence_threshold"),
        ({"clip_timestamps": ""}, "clip_timestamps"),
    ],
)
def test_chunked_names_unsupported_options(no_model, kwargs, names):
    """A plain ValueError naming every unsupported option, before the model loads."""
    expected = f"long_form='chunked' does not support: {names}"
    with pytest.raises(ValueError) as e:
        tm.transcribe("x.wav", long_form="chunked", **kwargs)
    assert type(e.value) is ValueError and str(e.value) == expected


@pytest.mark.parametrize("clip", ["0", [0], [0.0], "0.0"])
def test_chunked_accepts_default_sequential_options(no_model, clip):
    with pytest.raises(_ReachedError):
        tm.transcribe(
            "x.wav",
            long_form="chunked",
            clip_timestamps=clip,
            condition_on_previous_text=False,
        )


def test_picked_names_are_transcribe_parameters():
    """``pick`` passes arguments by name: Thresholds and Context's settings must be named as
    transcribe()'s parameters, or they'd silently get their defaults (or no value)."""
    params = set(inspect.signature(tm.transcribe).parameters)
    built = {"model", "tokenizer", "mel", "content_frames", "dtype", "decode_options"}
    built |= {"temperatures", "thresholds"}
    assert set(tm.Thresholds.model_fields) <= params
    assert set(tm.Context.model_fields) - built <= params


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"long_form": "chunked", "chunk_length_s": 20, "stride_length_s": 10},
            "chunk_length_s must be larger than 2 \\* stride_length_s",
        ),
        ({"clip_timestamps": "a,b"}, "could not convert string to float"),
    ],
)
def test_checked_before_loading(no_model, kwargs, message):
    with pytest.raises(ValueError, match=message):
        tm.transcribe("x.wav", **kwargs)


# ---------------------------------------------------------------- setup steps


def test_parse_clips():
    assert tm.parse_clips([0.0], 5000) == [(0, 5000)]
    assert tm.parse_clips([], 5000) == [(0, 5000)]
    assert tm.parse_clips([1, 2, 10], 5000) == [(100, 200), (1000, 5000)]
    assert tm.parse_clips([1, 90], 5000) == [(100, 5000)]


# ---------------------------------------------------------------- decoding steps


def test_is_silent_and_needs_retry():
    th = tm.Thresholds()
    assert th.is_silent(result(no_speech_prob=0.9, avg_logprob=-1.5))
    assert not th.is_silent(
        result(no_speech_prob=0.9, avg_logprob=-0.5)
    )  # probable text
    assert not tm.Thresholds(no_speech_threshold=None).is_silent(
        result(no_speech_prob=0.9)
    )
    assert th.needs_retry(result(compression_ratio=3.0))
    assert th.needs_retry(result(avg_logprob=-1.5))
    assert not th.needs_retry(result(avg_logprob=-1.5, no_speech_prob=0.9))  # silence


def test_decoding_options_drop_beam_when_sampling():
    base = {"beam_size": 5, "patience": 1.0, "best_of": 3, "language": "no"}
    assert tm.decoding_options(base, 0.0, [1]).beam_size == 5
    assert tm.decoding_options(base, 0.0, [1]).best_of is None
    sampled = tm.decoding_options(base, 0.4, [1])
    assert (sampled.beam_size, sampled.patience, sampled.best_of) == (None, None, 3)


# ---------------------------------------------------------------- segments and seek


def test_pairs_and_single_ending(tok):
    d = read([ts(0), 100, 101, ts(3), ts(3), 102, ts(8.8)])
    w = window(seek=12000)
    segs = d.segments(w, tok)
    assert [(round(s.start, 2), round(s.end, 2)) for s in segs] == [
        (120.0, 123.0),
        (123.0, 128.8),
    ]
    assert d.next_seek(w, None) == 15000


def test_early_end_resume(tok):
    d = read([ts(0), 100, ts(3), ts(3), 102, ts(8.8)])
    assert d.next_seek(window(), 5) == 880  # 21.2 s unread > 5 s: resume at 8.8 s
    assert d.next_seek(window(), 25) == 3000  # not enough unread: skip the window


def test_unfinished_segment_is_dropped_and_resumed(tok):
    d = read([ts(0), 100, ts(3), ts(3), 102, 103])
    assert len(d.segments(window(), tok)) == 1
    assert d.next_seek(window(), None) == 300


def test_no_pair_is_one_segment(tok):
    d = read([ts(0), 100, ts(4)])
    (seg,) = d.segments(window(size=2000), tok)
    assert (seg.start, round(seg.end, 2)) == (0.0, 4.0)
    assert d.next_seek(window(size=2000), None) == 2000


def test_empty_segment_is_cleared_in_a_copy(tok):
    d = read([ts(0), 220, ts(1)])  # 220 = " "
    (seg,) = d.segments(window(), tok)
    assert "words" not in seg.to_dict()
    assert seg.is_empty
    cleared = seg.cleared()
    assert cleared.to_dict()["words"] == [] and cleared.tokens == []
    assert seg.tokens and "words" not in seg.to_dict()  # the input is left as it was


# ---------------------------------------------------------------- word-timing steps


def word(w, start, end, p=0.9):
    return {"word": w, "start": start, "end": end, "probability": p}


def test_anomaly_scoring():
    assert not tm.is_segment_anomaly(None)
    ok = tm.Segment.model_construct(
        words=[word(" hei", 0.0, 0.4), word(" der", 0.4, 0.8)]
    )
    bad = tm.Segment.model_construct(words=[word(" x", 0.0, 0.05, p=0.01)])
    assert not tm.is_segment_anomaly(ok) and tm.is_segment_anomaly(bad)
    assert tm.next_words_segment([tm.Segment.model_construct(words=[]), ok]) is ok


def test_last_end():
    a = tm.Segment.model_construct(end=3.0, words=[word(" a", 1.0, 2.5)])
    b = tm.Segment.model_construct(end=5.0, words=[])
    assert tm.last_end([a, b]) == 2.5
    assert tm.last_end([b]) == 5.0
    assert tm.last_end([]) is None


def test_commit_owns_the_state_changes(tok):
    d = read([ts(0), 100, ts(2), ts(2), 220, ts(3)])  # 220 = " "
    speech, blank = d.segments(window(), tok)
    segs = [
        speech.model_copy(update={"words": [word(" a", 0.5, 1.5)]}),
        blank.model_copy(update={"words": [word(" ", 2.2, 2.9)]}),
    ]
    state = tm.SequentialState.model_construct(seek=0, tokens=[1])
    outcome = tm.WindowOutcome.model_construct(segments=segs, seek=150)
    state.commit(outcome, result(), condition_on_previous_text=True)
    assert [s.id for s in state.segments] == [0, 1]
    assert (state.segments[1].text, state.segments[1].words) == ("", [])
    assert state.last_speech_timestamp == 2.9  # read before the blank lost its words
    assert state.tokens == [1, *speech.tokens] and state.seek == 150
    assert segs[0].id is None and segs[1].words  # the outcome is left as it was


# ---------------------------------------------------------------- end to end

CASES = {
    "greedy": {},
    "beam": {"beam_size": 2},
    "beam_tf": {"beam_size": 2, "beam_scorer": "tf", "silence_padding": True},
    "early_end": {"early_end_resume_s": 1.0, "condition_on_previous_text": False},
    "words": {"word_timestamps": True},
    # on random weights every word is an anomaly: both skip paths (discard the window, truncate
    # its segments) run and nothing survives
    "words_hallucination": {
        "word_timestamps": True,
        "hallucination_silence_threshold": 3,
    },
    "clips_prompt": {"clip_timestamps": "2,20,30", "initial_prompt": "Hei og hallo"},
    "chunked_words": {"long_form": "chunked", "word_timestamps": True, "batch_size": 2},
}


@pytest.fixture(scope="module")
def noise():
    return (
        np.random.default_rng(0).normal(scale=0.1, size=16_000 * 45).astype(np.float32)
    )


@pytest.mark.parametrize("name", CASES)
def test_transcribes(monkeypatch, tiny_model, noise, name):
    """Every mode runs end to end: several windows decoded, numbered segments in order."""
    monkeypatch.setattr(tm, "get_model", lambda p, d: tiny_model)
    decode, calls = tiny_model.decode, []

    def counted(mel, options):
        calls.append(options.temperature)
        return decode(mel, options)

    monkeypatch.setattr(tiny_model, "decode", counted)
    mx.random.seed(0)  # temperature fallback samples
    out = tm.transcribe(noise, language="no", fp16=False, **CASES[name])
    assert len(calls) > 1
    assert set(out) == {"text", "segments", "language"} and out["language"] == "no"
    segments = out["segments"]
    if name != "words_hallucination":
        assert segments, "case produced no segments; it tests nothing"
    assert all(s["start"] <= s["end"] for s in segments)
    if CASES[name].get("long_form") != "chunked":
        assert [s["id"] for s in segments] == list(range(len(segments)))
