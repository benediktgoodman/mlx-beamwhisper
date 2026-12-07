"""
Tests for BeamSearchDecoder correctness.

This tests the mathematical properties that should hold for beam search:
1. EOT sequences should be removed from active beams
2. Exactly beam_size active beams maintained per audio sample
3. Finished sequences accumulate separately
4. Best sequences are selected at the end
"""

import mlx.core as mx
import numpy as np

from mlx_beamwhisper.decoding import BeamSearchDecoder


class MockInference:
    """Mock inference engine for testing."""

    def __init__(self):
        self.rearrange_call_count = 0
        self.last_source_indices = None

    def rearrange_kv_cache(self, source_indices):
        """Track rearrangement calls."""
        self.rearrange_call_count += 1
        self.last_source_indices = source_indices


def test_eot_routing():
    """Test that EOT sequences are properly routed to finished pool."""
    print("\n=== Test 1: EOT Routing ===")

    beam_size = 3
    eot_token = 50257
    vocab_size = 51000

    inference = MockInference()
    decoder = BeamSearchDecoder(beam_size, eot_token, inference, patience=1.0)

    tokens = mx.array(
        [
            [1, 2, 3, 4],
            [1, 2, 3, 5],
            [1, 2, 3, 6],
        ]
    )

    logits_np = np.ones((3, vocab_size), dtype=np.float32) * -10.0
    logits_np[0, eot_token] = 10.0  # Beam 0 should pick EOT
    logits_np[1, 100] = 10.0  # Beam 1 should pick token 100
    logits_np[2, 101] = 10.0  # Beam 2 should pick token 101
    logits = mx.array(logits_np)

    sum_logprobs = mx.zeros(3)

    new_tokens, _completed, new_sum_logprobs = decoder.update(
        tokens, logits, sum_logprobs
    )

    print(f"Input beams       : {tokens.shape[0]}")
    print(f"Output beams      : {new_tokens.shape[0]}")
    print(f"Finished sequences: {len(decoder.finished_sequences[0])}")

    # Batch structure
    assert new_tokens.shape[0] == beam_size, (
        f"Expected {beam_size} active beams, got {new_tokens.shape[0]}"
    )
    assert len(decoder.finished_sequences) == 1, "Should have 1 audio sample"

    # EOT routed to finished pool
    finished_seqs = decoder.finished_sequences[0]
    assert len(finished_seqs) > 0, "EOT sequence should be in finished pool"

    # The pool maps each finished sequence (EOT appended) to its score; a step-0 EOT is
    # a valid real-world case (silent audio)
    ((first_seq, score),) = finished_seqs.items()
    assert first_seq == (1, 2, 3, 4, eot_token), f"unexpected sequence {first_seq}"
    assert isinstance(score, float), "Score should be a float"
    assert np.isfinite(score), "Score should be finite"

    # Active beams must not end with EOT
    new_tokens_list = new_tokens.tolist()
    active_ends_with_eot = any(seq[-1] == eot_token for seq in new_tokens_list)
    assert not active_ends_with_eot, "Active beams should not end with EOT"

    # Run a second step and verify finish_step advances
    logits_np2 = np.ones((3, vocab_size), dtype=np.float32) * -10.0
    logits_np2[0, eot_token] = 10.0
    logits_np2[1, eot_token] = 10.0
    logits_np2[2, 102] = 10.0
    logits2 = mx.array(logits_np2)

    decoder.update(new_tokens, logits2, new_sum_logprobs)

    later_finished = decoder.finished_sequences[0]
    assert first_seq in later_finished, "Step-0 sequence should stay finished"
    later = [seq for seq in later_finished if len(seq) > len(first_seq)]
    assert later, "Beams picking EOT on step 1 should be finished"
    assert all(seq[-1] == eot_token for seq in later)

    print("✓ EOT routing test passed!")


def test_beam_count_consistency():
    """Test that exactly beam_size active beams are maintained."""
    print("\n=== Test 2: Beam Count Consistency ===")

    beam_size = 5
    eot_token = 50257
    vocab_size = 51000

    inference = MockInference()
    decoder = BeamSearchDecoder(beam_size, eot_token, inference, patience=1.0)

    # Test with 2 audio samples
    n_audio = 2
    tokens = mx.array(
        [
            # Audio 0 - 5 beams
            [1, 2, 3],
            [1, 2, 4],
            [1, 2, 5],
            [1, 2, 6],
            [1, 2, 7],
            # Audio 1 - 5 beams
            [1, 3, 8],
            [1, 3, 9],
            [1, 3, 10],
            [1, 3, 11],
            [1, 3, 12],
        ]
    )

    # Random logits (some beams will naturally score higher)
    np.random.seed(42)
    logits_np = np.random.randn(n_audio * beam_size, vocab_size)
    logits = mx.array(logits_np)

    sum_logprobs = mx.zeros(n_audio * beam_size)

    # Run update
    new_tokens, _completed, _new_sum_logprobs = decoder.update(
        tokens, logits, sum_logprobs
    )

    print(f"Input total beams: {tokens.shape[0]}")
    print(f"Output total beams: {new_tokens.shape[0]}")
    print(f"Expected: {n_audio * beam_size}")

    # Should maintain exactly beam_size beams per audio sample
    # (unless some finished, but we should backfill)
    expected_beams = n_audio * beam_size
    actual_beams = new_tokens.shape[0]

    print(f"Beam count correct: {actual_beams == expected_beams}")
    assert actual_beams == expected_beams, (
        f"Expected {expected_beams} beams, got {actual_beams}"
    )

    print("✓ Beam count consistency test passed!")


def test_score_ordering():
    """Test that higher-scoring sequences are preferred."""
    print("\n=== Test 3: Score Ordering ===")

    beam_size = 3
    eot_token = 50257
    vocab_size = 100

    inference = MockInference()
    decoder = BeamSearchDecoder(beam_size, eot_token, inference, patience=1.0)

    tokens = mx.array(
        [
            [1, 2],
            [1, 3],
            [1, 4],
        ]
    )

    # Create logits where we know the ranking
    # Beam 0 + token 10 -> logprob ~2.0
    # Beam 1 + token 20 -> logprob ~1.0
    # Beam 2 + token 30 -> logprob ~0.0
    logits = mx.ones((3, vocab_size)) * -100.0
    logits_np = np.array(logits)
    logits_np[0, 10] = 2.0
    logits_np[1, 20] = 1.0
    logits_np[2, 30] = 0.0
    logits_np[0, 11] = 2.5  # Best alternative from beam 0
    logits = mx.array(logits_np)

    sum_logprobs = mx.zeros(3)

    _new_tokens, _completed, new_sum_logprobs = decoder.update(
        tokens, logits, sum_logprobs
    )

    # Check that scores are in descending order
    scores = new_sum_logprobs.tolist()
    print(f"Output scores: {scores}")

    # Scores should be sorted (or at least top ones should be higher)
    is_descending = all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    print(f"Scores in descending order: {is_descending}")

    # At minimum, check that best score is first
    assert scores[0] >= scores[1], "Best score should be first (or tied)"
    assert scores[1] >= scores[2], "Scores should be ordered"

    print("✓ Score ordering test passed!")


def test_patience_mechanism():
    """Test that patience parameter controls when to stop."""
    print("\n=== Test 4: Patience Mechanism ===")

    beam_size = 3
    eot_token = 50257
    vocab_size = 51000
    patience = 1.5  # max_candidates = 3 * 1.5 = 4.5 -> 4

    inference = MockInference()
    decoder = BeamSearchDecoder(beam_size, eot_token, inference, patience=patience)

    print(f"Beam size: {beam_size}")
    print(f"Patience: {patience}")
    print(f"Max candidates: {decoder.max_candidates}")

    assert decoder.max_candidates == round(beam_size * patience), (
        "Max candidates calculation"
    )

    # Simulate multiple rounds where sequences finish
    tokens = mx.array([[1, 2, 3], [1, 2, 4], [1, 2, 5]])

    for round_num in range(1, 6):
        # Create logits favoring EOT for all beams
        logits = mx.ones((tokens.shape[0], vocab_size)) * -10.0
        logits_np = np.array(logits)
        for i in range(tokens.shape[0]):
            logits_np[i, eot_token] = 5.0
            logits_np[i, 100 + i + round_num] = 3.0  # Alternative
        logits = mx.array(logits_np)

        sum_logprobs = mx.zeros(tokens.shape[0])

        tokens, completed, sum_logprobs = decoder.update(tokens, logits, sum_logprobs)

        finished_count = len(decoder.finished_sequences[0])
        print(
            f"Round {round_num}: {finished_count} finished sequences, completed={completed}"
        )

        if completed:
            print(f"Search completed after {round_num} rounds")
            break

    final_finished = len(decoder.finished_sequences[0])
    print(f"Final finished sequences: {final_finished}")
    assert final_finished >= decoder.max_candidates, (
        "Should have enough finished sequences"
    )

    print("✓ Patience mechanism test passed!")


def test_kv_cache_rearrangement():
    """Test that KV cache is rearranged correctly."""
    print("\n=== Test 5: KV Cache Rearrangement ===")

    beam_size = 3
    eot_token = 50257
    vocab_size = 100

    inference = MockInference()
    decoder = BeamSearchDecoder(beam_size, eot_token, inference, patience=1.0)

    tokens = mx.array(
        [
            [1, 2, 10],
            [1, 2, 20],
            [1, 2, 30],
        ]
    )

    # Create logits where beam 2 has best score, beam 0 has second, beam 1 has third
    logits = mx.ones((3, vocab_size)) * -10.0
    logits_np = np.array(logits)
    logits_np[2, 50] = 10.0  # Best
    logits_np[0, 51] = 8.0  # Second
    logits_np[1, 52] = 6.0  # Third
    logits = mx.array(logits_np)

    sum_logprobs = mx.zeros(3)

    _new_tokens, _completed, _new_sum_logprobs = decoder.update(
        tokens, logits, sum_logprobs
    )

    print(f"KV cache rearrange called: {inference.rearrange_call_count} times")
    print(f"Source indices: {inference.last_source_indices}")

    assert inference.rearrange_call_count > 0, "KV cache should have been rearranged"
    assert inference.last_source_indices is not None, (
        "Source indices should be recorded"
    )
    assert len(inference.last_source_indices) == beam_size, (
        f"Should have {beam_size} source indices"
    )

    # Verify source indices are valid (0, 1, or 2 for 3 beams)
    for idx in inference.last_source_indices:
        assert 0 <= idx < beam_size, f"Invalid source index: {idx}"

    print("✓ KV cache rearrangement test passed!")
