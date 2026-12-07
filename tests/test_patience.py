from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np

from mlx_beamwhisper.decoding import BeamSearchDecoder


# ── decoder-driving helpers ──────────────────────────────────────────────────

EOT = 50256
VOCAB_SIZE = 50257


def make_inference_mock() -> MagicMock:
    mock = MagicMock()
    mock.rearrange_kv_cache = MagicMock()
    return mock


def make_initial_tokens(
    n_audio: int, beam_size: int, sample_begin: int
) -> list[list[int]]:
    prefix = list(range(1, sample_begin + 1))
    return [prefix[:] for _ in range(n_audio * beam_size)]


def make_logits(
    n_batch: int, vocab_size: int, favoured_tokens: list[int]
) -> np.ndarray:
    logits = np.full((n_batch, vocab_size), -10.0, dtype=np.float32)
    for slot, tok in enumerate(favoured_tokens):
        logits[slot % n_batch, tok] = 10.0
    return logits


def run_decoder(decoder, initial_tokens, logits_sequence):
    decoder.reset()
    tokens = mx.array(initial_tokens)
    sum_logprobs = mx.zeros(tokens.shape[0])
    n_audio = tokens.shape[0] // decoder.beam_size

    for logits_np in logits_sequence:
        logits = mx.array(logits_np)
        tokens, completed, sum_logprobs = decoder.update(tokens, logits, sum_logprobs)
        if completed:
            break

    tokens = tokens.reshape(n_audio, decoder.beam_size, -1)
    sum_logprobs = sum_logprobs.reshape(n_audio, decoder.beam_size)
    return decoder.finalize(tokens, sum_logprobs)


def extract_best_sequences(tokens, sum_logprobs, eot, sample_begin):
    tokens_list = tokens.tolist()
    logprobs_list = sum_logprobs.tolist()
    results = []
    for audio_seqs, audio_scores in zip(tokens_list, logprobs_list, strict=True):
        trimmed = []
        for seq in audio_seqs:
            body = seq[sample_begin:]
            if eot in body:
                body = body[: body.index(eot)]
            trimmed.append(body)
        scored = [
            (score / max(len(seq), 1), seq)
            for seq, score in zip(trimmed, audio_scores, strict=True)
        ]
        best = max(scored, key=lambda x: x[0])[1]
        results.append(best)
    return results


def make_new_decoder(beam_size, patience=None):

    return BeamSearchDecoder(
        beam_size=beam_size,
        eot=EOT,
        inference=make_inference_mock(),
        patience=patience,
    )


# ── patience > 1 ──────────────────────────────────────────────────────────────


class TestPatience:
    def test_patience_accumulates_more_candidates(self):
        """patience=2.0 with beam_size=2 should accumulate up to 4 finished beams
        before completing, rather than stopping at 2."""
        decoder = make_new_decoder(beam_size=2, patience=2.0)
        assert decoder.max_candidates == 4

        initial = make_initial_tokens(1, 2, sample_begin=3)
        logits_seq = [
            make_logits(2, VOCAB_SIZE, [10, 11]),
            make_logits(2, VOCAB_SIZE, [20, 21]),
            make_logits(2, VOCAB_SIZE, [EOT, EOT]),
            make_logits(2, VOCAB_SIZE, [EOT, EOT]),
        ]

        _tokens, lp = run_decoder(decoder, initial, logits_seq)
        # With patience=2.0 we should get more candidates than beam_size
        assert lp.shape[1] > 2

    def test_patience_1_completes_at_beam_size(self):
        """Default patience=1.0 should complete as soon as beam_size beams finish."""
        decoder = make_new_decoder(beam_size=2, patience=1.0)
        assert decoder.max_candidates == 2

        initial = make_initial_tokens(1, 2, sample_begin=3)
        logits_seq = [
            make_logits(2, VOCAB_SIZE, [10, 11]),
            make_logits(2, VOCAB_SIZE, [EOT, EOT]),
        ]

        _tokens, lp = run_decoder(decoder, initial, logits_seq)
        assert lp.shape[1] >= 2

    def test_patience_does_not_affect_best_sequence(self):
        """Increasing patience should not change which sequence scores highest."""
        initial = make_initial_tokens(1, 2, sample_begin=3)
        logits_seq = [
            make_logits(2, VOCAB_SIZE, [10, 11]),
            make_logits(2, VOCAB_SIZE, [20, 21]),
            make_logits(2, VOCAB_SIZE, [EOT, EOT]),
        ]

        decoder_p1 = make_new_decoder(beam_size=2, patience=1.0)
        decoder_p2 = make_new_decoder(beam_size=2, patience=2.0)

        tokens_p1, lp_p1 = run_decoder(decoder_p1, initial, logits_seq)
        tokens_p2, lp_p2 = run_decoder(decoder_p2, initial, logits_seq)

        best_p1 = extract_best_sequences(tokens_p1, lp_p1, EOT, sample_begin=3)
        best_p2 = extract_best_sequences(tokens_p2, lp_p2, EOT, sample_begin=3)

        assert best_p1 == best_p2


# ── beam_size=1 ───────────────────────────────────────────────────────────────


class TestBeamSizeOne:
    def test_beam_size_1_selects_argmax(self):
        """beam_size=1 should always pick the highest scoring token at each step,
        identical to greedy argmax decoding."""
        decoder = make_new_decoder(beam_size=1)
        initial = make_initial_tokens(1, 1, sample_begin=3)

        # Strongly favour token 42 at step 0, then 99, then EOT
        logits_seq = [
            make_logits(1, VOCAB_SIZE, [42]),
            make_logits(1, VOCAB_SIZE, [99]),
            make_logits(1, VOCAB_SIZE, [EOT]),
        ]

        tokens, lp = run_decoder(decoder, initial, logits_seq)
        best = extract_best_sequences(tokens, lp, EOT, sample_begin=3)

        assert best[0] == [42, 99]

    def test_beam_size_1_logprob_is_negative(self):
        """Cumulative log-prob must always be negative (log of probability < 1)."""
        decoder = make_new_decoder(beam_size=1)
        initial = make_initial_tokens(1, 1, sample_begin=3)

        logits_seq = [
            make_logits(1, VOCAB_SIZE, [10]),
            make_logits(1, VOCAB_SIZE, [20]),
            make_logits(1, VOCAB_SIZE, [EOT]),
        ]

        _, lp = run_decoder(decoder, initial, logits_seq)
        best_score = max(lp.tolist()[0])
        assert best_score < 0.0


# ── n_audio > 1 batching ──────────────────────────────────────────────────────


class TestBatching:
    def test_two_audio_samples_independent(self):
        """Each audio sample must decode independently — beam slots must not
        bleed across sample boundaries."""
        beam_size = 2
        n_audio = 2
        sample_begin = 3
        decoder = make_new_decoder(beam_size=beam_size)

        initial = make_initial_tokens(n_audio, beam_size, sample_begin)

        # Audio 0 beams favour tokens 10/11, audio 1 beams favour 100/101
        def batched_logits(
            tok_audio_0: list[int], tok_audio_1: list[int]
        ) -> np.ndarray:
            logits = np.full((n_audio * beam_size, VOCAB_SIZE), -10.0, dtype=np.float32)
            for j, tok in enumerate(tok_audio_0):
                logits[j, tok] = 10.0
            for j, tok in enumerate(tok_audio_1):
                logits[beam_size + j, tok] = 10.0
            return logits

        logits_seq = [
            batched_logits([10, 11], [100, 101]),
            batched_logits([20, 21], [200, 201]),
            batched_logits([EOT, EOT], [EOT, EOT]),
        ]

        tokens, lp = run_decoder(decoder, initial, logits_seq)
        best = extract_best_sequences(tokens, lp, EOT, sample_begin)

        # Audio 0 should only contain tokens from the 10s/20s range
        assert all(t < 50 for t in best[0]), f"Audio 0 contaminated: {best[0]}"
        # Audio 1 should only contain tokens from the 100s/200s range
        assert all(t >= 100 for t in best[1]), f"Audio 1 contaminated: {best[1]}"

    def test_batch_results_match_individual(self):
        """Batched decoding must produce identical results to running each
        audio sample through the decoder separately."""
        beam_size = 2
        sample_begin = 3

        def batched_logits(toks_0, toks_1):
            logits = np.full((beam_size * 2, VOCAB_SIZE), -10.0, dtype=np.float32)
            for j, t in enumerate(toks_0):
                logits[j, t] = 10.0
            for j, t in enumerate(toks_1):
                logits[beam_size + j, t] = 10.0
            return logits

        logits_seq_batched = [
            batched_logits([10, 11], [30, 31]),
            batched_logits([20, 21], [40, 41]),
            batched_logits([EOT, EOT], [EOT, EOT]),
        ]

        logits_seq_0 = [step[:beam_size] for step in logits_seq_batched]
        logits_seq_1 = [step[beam_size:] for step in logits_seq_batched]

        # Batched
        dec_batch = make_new_decoder(beam_size=beam_size)
        initial_batch = make_initial_tokens(2, beam_size, sample_begin)
        tok_batch, lp_batch = run_decoder(dec_batch, initial_batch, logits_seq_batched)
        best_batch = extract_best_sequences(tok_batch, lp_batch, EOT, sample_begin)

        # Individual
        dec_0 = make_new_decoder(beam_size=beam_size)
        initial_0 = make_initial_tokens(1, beam_size, sample_begin)
        tok_0, lp_0 = run_decoder(dec_0, initial_0, logits_seq_0)
        best_0 = extract_best_sequences(tok_0, lp_0, EOT, sample_begin)

        dec_1 = make_new_decoder(beam_size=beam_size)
        initial_1 = make_initial_tokens(1, beam_size, sample_begin)
        tok_1, lp_1 = run_decoder(dec_1, initial_1, logits_seq_1)
        best_1 = extract_best_sequences(tok_1, lp_1, EOT, sample_begin)

        assert best_batch[0] == best_0[0], (
            f"Audio 0 mismatch: {best_batch[0]} vs {best_0[0]}"
        )
        assert best_batch[1] == best_1[0], (
            f"Audio 1 mismatch: {best_batch[1]} vs {best_1[0]}"
        )


# ── sum_logprobs numerical stability ─────────────────────────────────────────


class TestLogprobStability:
    def test_logprobs_remain_finite_over_many_steps(self):
        """Cumulative log-probs must stay finite and negative over a long sequence."""
        n_steps = 100
        beam_size = 2
        decoder = make_new_decoder(beam_size=beam_size)
        initial = make_initial_tokens(1, beam_size, sample_begin=3)

        logits_seq = [
            make_logits(
                beam_size,
                VOCAB_SIZE,
                [i % (VOCAB_SIZE - 1), (i + 1) % (VOCAB_SIZE - 1)],
            )
            for i in range(n_steps)
        ]

        decoder.reset()
        tokens = mx.array(initial)
        sum_logprobs = mx.zeros(tokens.shape[0])

        for step, logits_np in enumerate(logits_seq):
            logits = mx.array(logits_np)
            tokens, _completed, sum_logprobs = decoder.update(
                tokens, logits, sum_logprobs
            )
            mx.eval(sum_logprobs)

            lp = np.array(sum_logprobs)
            assert not np.isnan(lp).any(), f"NaN in sum_logprobs at step {step}"
            assert not np.isposinf(lp).any(), f"+inf in sum_logprobs at step {step}"
            assert (lp <= 0).all(), f"Positive log-prob at step {step}: {lp}"

    def test_logprobs_decrease_monotonically(self):
        """Each step multiplies probability by a value <= 1, so cumulative
        log-prob must be non-increasing."""
        beam_size = 2
        decoder = make_new_decoder(beam_size=beam_size)
        initial = make_initial_tokens(1, beam_size, sample_begin=3)

        n_steps = 20
        logits_seq = [
            make_logits(
                beam_size,
                VOCAB_SIZE,
                [i % (VOCAB_SIZE - 1), (i + 1) % (VOCAB_SIZE - 1)],
            )
            for i in range(n_steps)
        ]

        decoder.reset()
        tokens = mx.array(initial)
        sum_logprobs = mx.zeros(tokens.shape[0])
        prev_lp = np.zeros(beam_size)

        for step, logits_np in enumerate(logits_seq):
            logits = mx.array(logits_np)
            tokens, _completed, sum_logprobs = decoder.update(
                tokens, logits, sum_logprobs
            )
            mx.eval(sum_logprobs)

            lp = np.array(sum_logprobs)
            assert (lp <= prev_lp + 1e-5).all(), (
                f"Log-prob increased at step {step}: {prev_lp} -> {lp}"
            )
            prev_lp = lp
