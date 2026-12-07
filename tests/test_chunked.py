"""Unit tests for chunked long-form planning and merging (no model, no inference)."""

import pytest
from mlx_whisper.tokenizer import get_tokenizer

from mlx_beamwhisper.chunked import (
    Candidate,
    parse_segments,
    plan_chunks,
    stitch,
    words_of,
)


TB = 50365  # <|0.00|> in the large-v3 vocab
P = 0.02


def ts(seconds: float) -> int:
    return TB + round(seconds / P)


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer(True, num_languages=100, language="no", task="transcribe")


# ---------------------------------------------------------------- plan_chunks


def test_plan_hop_is_chunk_minus_two_strides():
    assert plan_chunks(10000, 3000, 500) == [
        (0, 3000),
        (2000, 5000),
        (4000, 7000),
        (6000, 9000),
        (8000, 10000),
    ]


def test_plan_short_audio_is_one_chunk():
    assert plan_chunks(1200, 3000, 500) == [(0, 1200)]


def test_plan_rejects_non_positive_hop():
    with pytest.raises(ValueError):
        plan_chunks(10000, 2000, 1000)


# ---------------------------------------------------------------- parse_segments


def test_parse_pairs_and_single_ending(tok):
    toks = [ts(0), 100, 101, ts(3), ts(3), 102, ts(8.8)]
    segs = parse_segments(toks, TB, 120.0, 30.0, P, keep_unfinished=False)
    assert [(round(s, 2), round(e, 2)) for s, e, _ in segs] == [
        (120.0, 123.0),
        (123.0, 128.8),
    ]


def test_parse_drops_unfinished_tail_unless_last():
    toks = [ts(0), 100, ts(3), ts(3), 102, 103]  # tail cut by the window edge
    assert len(parse_segments(toks, TB, 0.0, 30.0, P, keep_unfinished=False)) == 1
    segs = parse_segments(toks, TB, 0.0, 30.0, P, keep_unfinished=True)
    assert len(segs) == 2 and segs[1][1] == 30.0


def test_parse_no_pair_needs_closing_timestamp():
    assert (
        parse_segments([ts(0), 100, 101], TB, 0.0, 30.0, P, keep_unfinished=False) == []
    )
    ((s, e, _),) = parse_segments(
        [ts(0), 100, ts(4)], TB, 0.0, 30.0, P, keep_unfinished=False
    )
    assert (s, round(e, 2)) == (0.0, 4.0)


# ---------------------------------------------------------------- stitch


def cand(tok, chunk, start, end, text):
    return Candidate(chunk, start, end, tok.encode(" " + text))


def text_of(tok, segs):
    return " ".join(tok.decode(s.tokens).strip() for s in segs)


def test_words_of_spreads_time_by_length(tok):
    (w1, w2) = words_of([cand(tok, 0, 10.0, 13.0, "ja hallo")], 0, tok)
    assert (w1.start, w2.end) == (10.0, 13.0) and w1.end == pytest.approx(
        10.0 + 3.0 * 2 / 7
    )  # "ja" is 2 of 7 letters


def test_stitch_joins_overlap_without_duplicates(tok):
    a = cand(tok, 0, 0.0, 9.0, "i dag skal vi snakke om været på Vestlandet")
    b = cand(tok, 1, 4.0, 14.0, "snakke om været på Vestlandet og regnet som kommer")
    assert text_of(tok, stitch([a, b], tok)) == (
        "i dag skal vi snakke om været på Vestlandet og regnet som kommer"
    )


def test_stitch_keeps_words_only_the_old_chunk_heard(tok):
    a = cand(
        tok, 0, 0.0, 12.0, "vi går hjem nå. Ja, i dag gikk det min vei. Det var fint"
    )
    b = cand(
        tok, 1, 2.0, 16.0, "vi går hjem nå. Det var fint i dag"
    )  # skipped a sentence
    out = text_of(tok, stitch([a, b], tok))
    assert "i dag gikk det min vei" in out and out.endswith("Det var fint i dag")


def test_stitch_keeps_old_words_when_new_chunk_stops_early(tok):
    a = cand(tok, 0, 0.0, 20.0, "en to tre fire fem seks sju åtte ni ti")
    b = cand(tok, 1, 8.0, 12.0, "fire fem seks")  # ended early
    assert text_of(tok, stitch([a, b], tok)) == "en to tre fire fem seks sju åtte ni ti"


def test_stitch_appends_by_time_when_nothing_agrees(tok):
    a = cand(tok, 0, 0.0, 5.0, "første klipp her")
    b1 = cand(tok, 1, 3.0, 5.0, "noe helt annet")  # inside what is already transcribed
    b2 = cand(tok, 1, 6.0, 9.0, "andre klipp der")
    assert text_of(tok, stitch([a, b1, b2], tok)) == "første klipp her andre klipp der"


def test_stitch_segments_are_runs_from_one_candidate(tok):
    a = cand(tok, 0, 0.0, 9.0, "i dag skal vi snakke om været på Vestlandet")
    b = cand(tok, 1, 4.0, 14.0, "snakke om været på Vestlandet og regnet som kommer")
    segs = stitch([a, b], tok)
    assert [s.chunk for s in segs] == [0, 1]
    assert segs[0].start == 0.0 and segs[-1].end == 14.0
