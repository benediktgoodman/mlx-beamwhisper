"""Equivalence tests: OpenAI's torch BeamSearchDecoder vs the MLX BeamSearchDecoder.

Generates logits as numpy arrays, feeds identical inputs to both decoders, and
compares outputs at each decoding step against the torch reference (gold standard).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from mlx_beamwhisper.decoding import BeamSearchDecoder


# ---------------------------------------------------------------------------
# Reference: OpenAI's torch BeamSearchDecoder (verbatim from upstream)
# ---------------------------------------------------------------------------


class TorchInference:
    """Minimal mock that only tracks rearrange calls."""

    def __init__(self) -> None:
        self.rearrange_log: list[list[int]] = []

    def rearrange_kv_cache(self, source_indices) -> None:
        self.rearrange_log.append(list(source_indices))

    def cleanup_caching(self) -> None:
        pass


class TorchBeamSearchDecoder:
    """OpenAI's reference implementation — copied verbatim."""

    def __init__(
        self,
        beam_size: int,
        eot: int,
        inference: TorchInference,
        patience: float | None = None,
    ):
        self.beam_size = beam_size
        self.eot = eot
        self.inference = inference
        self.patience = patience or 1.0
        self.max_candidates: int = round(beam_size * self.patience)
        self.finished_sequences = None

        assert self.max_candidates > 0, (
            f"Invalid beam size ({beam_size}) or patience ({patience})"
        )

    def reset(self):
        self.finished_sequences = None

    def update(
        self, tokens: Tensor, logits: Tensor, sum_logprobs: Tensor
    ) -> tuple[Tensor, bool]:
        if tokens.shape[0] % self.beam_size != 0:
            raise ValueError(f"{tokens.shape}[0] % {self.beam_size} != 0")

        n_audio = tokens.shape[0] // self.beam_size
        if self.finished_sequences is None:
            self.finished_sequences = [{} for _ in range(n_audio)]

        logprobs = F.log_softmax(logits.float(), dim=-1)
        next_tokens, source_indices, finished_sequences = [], [], []
        for i in range(n_audio):
            scores, sources, finished = {}, {}, {}

            for j in range(self.beam_size):
                idx = i * self.beam_size + j
                prefix = tokens[idx].tolist()
                for logprob, token in zip(
                    *logprobs[idx].topk(self.beam_size + 1), strict=True
                ):
                    new_logprob = (sum_logprobs[idx] + logprob).item()
                    sequence = (*prefix, token.item())
                    scores[sequence] = new_logprob
                    sources[sequence] = idx

            saved = 0
            for sequence in sorted(scores, key=scores.get, reverse=True):
                if sequence[-1] == self.eot:
                    finished[sequence] = scores[sequence]
                else:
                    sum_logprobs[len(next_tokens)] = scores[sequence]
                    next_tokens.append(sequence)
                    source_indices.append(sources[sequence])
                    saved += 1
                    if saved == self.beam_size:
                        break

            finished_sequences.append(finished)

        tokens = torch.tensor(next_tokens, device=tokens.device)
        self.inference.rearrange_kv_cache(source_indices)

        assert len(self.finished_sequences) == len(finished_sequences)
        for previously_finished, newly_finished in zip(
            self.finished_sequences, finished_sequences, strict=True
        ):
            for seq in sorted(newly_finished, key=newly_finished.get, reverse=True):
                if len(previously_finished) >= self.max_candidates:
                    break
                previously_finished[seq] = newly_finished[seq]

        completed = all(
            len(sequences) >= self.max_candidates
            for sequences in self.finished_sequences
        )
        return tokens, completed

    def finalize(self, preceding_tokens: Tensor, sum_logprobs: Tensor):
        sum_logprobs = sum_logprobs.cpu()
        for i, sequences in enumerate(self.finished_sequences):
            if len(sequences) < self.beam_size:
                for j in list(np.argsort(sum_logprobs[i]))[::-1]:
                    sequence = [*preceding_tokens[i, j].tolist(), self.eot]
                    sequences[tuple(sequence)] = sum_logprobs[i][j].item()
                    if len(sequences) >= self.beam_size:
                        break

        tokens: list[list[Tensor]] = [
            [torch.tensor(seq) for seq in sequences]
            for sequences in self.finished_sequences
        ]
        sum_logprobs_out: list[list[float]] = [
            list(sequences.values()) for sequences in self.finished_sequences
        ]
        return tokens, sum_logprobs_out


# ---------------------------------------------------------------------------
# MLX mock inference
# ---------------------------------------------------------------------------


class MlxInference:
    """Minimal mock that only tracks rearrange calls."""

    def __init__(self) -> None:
        self.rearrange_log: list[list[int]] = []

    def rearrange_kv_cache(self, source_indices) -> None:
        self.rearrange_log.append(list(source_indices))

    def reset(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Whisper special token ids (multilingual, 99 languages).
# See tokenizer.py `get_encoding()` for the full layout:
#   base GPT-2 vocab:  0-50256
#   special tokens:    50257-50363
#   timestamps:        50364-51864
EOT = 50257  # <|endoftext|>
VOCAB_SIZE = 51865  # 50257 base + 1608 special/timestamp tokens
PREFIX = [  # typical SOT sequence for English transcription
    50258,  # <|startoftranscript|>
    50259,  # <|en|>
    50359,  # <|transcribe|>
    50363,  # <|notimestamps|>
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_logits_np(
    rng: np.random.Generator,
    n_batch: int,
    vocab_size: int = VOCAB_SIZE,
    *,
    spiky_tokens: dict[tuple[int, int], float] | None = None,
) -> np.ndarray:
    """Generate random logits as numpy, optionally spiking specific positions.

    Args:
        rng: Numpy random generator for reproducibility.
        n_batch: Batch size (n_audio * beam_size).
        vocab_size: Vocabulary size.
        spiky_tokens: Mapping of ``(batch_idx, token_id) -> logit_value`` to
            force specific tokens to win in specific beam slots.

    Returns:
        Logits array of shape ``(n_batch, vocab_size)``.
    """
    logits = rng.standard_normal((n_batch, vocab_size)).astype(np.float32)
    if spiky_tokens:
        for (b, t), val in spiky_tokens.items():
            logits[b, t] = val
    return logits


def run_torch_step(
    decoder: TorchBeamSearchDecoder,
    tokens_np: np.ndarray,
    logits_np: np.ndarray,
    sum_logprobs_np: np.ndarray,
) -> tuple[np.ndarray, bool, np.ndarray]:
    """Run one torch decoder step and return results as numpy."""
    tokens_t = torch.tensor(tokens_np, dtype=torch.long)
    logits_t = torch.tensor(logits_np, dtype=torch.float32)
    sum_logprobs_t = torch.tensor(sum_logprobs_np, dtype=torch.float32)

    tokens_out, completed = decoder.update(tokens_t, logits_t, sum_logprobs_t)

    tokens_out_np = tokens_out.numpy().copy()
    n_batch = tokens_out_np.shape[0]
    sum_logprobs_out_np = sum_logprobs_t[:n_batch].detach().numpy().copy()
    return tokens_out_np, bool(completed), sum_logprobs_out_np


def run_mlx_step(
    decoder,
    tokens_np: np.ndarray,
    logits_np: np.ndarray,
    sum_logprobs_np: np.ndarray,
) -> tuple[np.ndarray, bool, np.ndarray]:
    """Run one MLX decoder step and return results as numpy."""
    tokens_mx = mx.array(tokens_np)
    logits_mx = mx.array(logits_np)
    sum_logprobs_mx = mx.array(sum_logprobs_np)

    tokens_out, completed, sum_logprobs_out = decoder.update(
        tokens_mx, logits_mx, sum_logprobs_mx
    )
    mx.eval(tokens_out, sum_logprobs_out)

    return np.array(tokens_out), bool(completed), np.array(sum_logprobs_out)


# ---------------------------------------------------------------------------
# Finalize comparison helper
# ---------------------------------------------------------------------------


def extract_finalize_results(
    tokens, scores, audio_idx: int, *, from_torch: bool
) -> dict[tuple[int, ...], float]:
    """Extract finalize output as ``{sequence_tuple: score}`` dict.

    Sequences are stripped of trailing EOT padding so that torch's
    variable-length output and MLX's padded arrays compare equally.
    """

    def strip_pad(seq_list: list[int]) -> tuple[int, ...]:
        while len(seq_list) > 1 and seq_list[-1] == EOT:
            seq_list.pop()
        seq_list.append(EOT)
        return tuple(seq_list)

    results: dict[tuple[int, ...], float] = {}
    if from_torch:
        for seq_tensor, score in zip(tokens[audio_idx], scores[audio_idx], strict=True):
            results[strip_pad(seq_tensor.tolist())] = float(score)
    else:
        for j in range(tokens.shape[1]):
            seq = strip_pad(tokens[audio_idx, j].tolist())
            results[seq] = float(scores[audio_idx, j])
    return results


def assert_finalize_match(
    t_tok, t_sc, m_tok, m_sc, audio_idx: int, atol: float = 1e-4
) -> None:
    """Compare finalize results: exact sequence match, tolerant score match.

    Sequences must match exactly. Scores are compared with ``atol`` to
    accommodate float32 precision drift between torch's fused
    ``F.log_softmax`` and MLX's two-op ``x - logsumexp(x)`` — see
    ``TestFinalize`` docstring for details.
    """
    t_results = extract_finalize_results(t_tok, t_sc, audio_idx, from_torch=True)
    m_results = extract_finalize_results(m_tok, m_sc, audio_idx, from_torch=False)

    assert set(t_results.keys()) == set(m_results.keys()), (
        f"Audio {audio_idx}: sequences differ\n"
        f"  torch only: {set(t_results.keys()) - set(m_results.keys())}\n"
        f"  mlx only:   {set(m_results.keys()) - set(t_results.keys())}"
    )

    for seq in t_results:
        np.testing.assert_allclose(
            t_results[seq],
            m_results[seq],
            atol=atol,
            err_msg=(f"Audio {audio_idx}: score mismatch for sequence ...{seq[-4:]}"),
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def rng():
    return np.random.default_rng(42)


def _make_decoders(beam_size: int, patience: float | None = None):
    """Create a matched torch + MLX decoder pair with mock inference."""
    torch_inf = TorchInference()
    mlx_inf = MlxInference()
    torch_dec = TorchBeamSearchDecoder(beam_size, EOT, torch_inf, patience)
    mlx_dec = BeamSearchDecoder(beam_size, EOT, mlx_inf, patience)
    torch_dec.reset()
    mlx_dec.reset()
    return torch_dec, mlx_dec, torch_inf, mlx_inf


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSingleStepEquivalence:
    """Feed identical inputs for one step and compare surviving beams."""

    def test_single_audio_beam3(self, rng):
        beam_size = 3
        n_batch = 1 * beam_size

        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size)

        tokens_np = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        logits_np = make_logits_np(rng, n_batch)
        sum_lp = np.zeros(n_batch, dtype=np.float32)

        t_tok, t_done, t_lp = run_torch_step(torch_dec, tokens_np, logits_np, sum_lp)
        m_tok, m_done, m_lp = run_mlx_step(mlx_dec, tokens_np, logits_np, sum_lp)

        assert t_done == m_done, f"completed mismatch: torch={t_done}, mlx={m_done}"
        np.testing.assert_array_equal(
            t_tok[:, -1], m_tok[:, -1], err_msg="Next tokens differ"
        )
        np.testing.assert_allclose(t_lp, m_lp, atol=1e-5, err_msg="sum_logprobs differ")

    def test_two_audios_beam2(self, rng):
        beam_size = 2
        n_batch = 2 * beam_size

        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size)

        tokens_np = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        logits_np = make_logits_np(rng, n_batch)
        sum_lp = np.zeros(n_batch, dtype=np.float32)

        t_tok, t_done, t_lp = run_torch_step(torch_dec, tokens_np, logits_np, sum_lp)
        m_tok, m_done, m_lp = run_mlx_step(mlx_dec, tokens_np, logits_np, sum_lp)

        assert t_done == m_done
        np.testing.assert_array_equal(t_tok[:, -1], m_tok[:, -1])
        np.testing.assert_allclose(t_lp, m_lp, atol=1e-5)


class TestMultiStepEquivalence:
    """Run several steps with pre-scripted logits, compare at each step."""

    def test_three_steps_beam3(self, rng):
        beam_size = 3
        n_batch = 1 * beam_size
        n_steps = 3

        torch_dec, mlx_dec, torch_inf, mlx_inf = _make_decoders(beam_size)
        all_logits = [make_logits_np(rng, n_batch) for _ in range(n_steps)]

        t_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        m_tokens = t_tokens.copy()
        t_lp = np.zeros(n_batch, dtype=np.float32)
        m_lp = t_lp.copy()

        for step, logits_np in enumerate(all_logits):
            t_tokens, t_done, t_lp = run_torch_step(
                torch_dec, t_tokens, logits_np, t_lp
            )
            m_tokens, m_done, m_lp = run_mlx_step(mlx_dec, m_tokens, logits_np, m_lp)

            assert t_done == m_done, f"Step {step}: completed mismatch"
            np.testing.assert_array_equal(
                t_tokens[:, -1],
                m_tokens[:, -1],
                err_msg=f"Step {step}: next tokens differ",
            )
            np.testing.assert_allclose(
                t_lp,
                m_lp,
                atol=1e-5,
                err_msg=f"Step {step}: sum_logprobs differ",
            )

        assert torch_inf.rearrange_log == mlx_inf.rearrange_log, (
            "KV cache rearrange sequences differ"
        )

    def test_five_steps_two_audios(self, rng):
        beam_size = 3
        n_batch = 2 * beam_size
        n_steps = 5

        torch_dec, mlx_dec, torch_inf, mlx_inf = _make_decoders(beam_size)
        all_logits = [make_logits_np(rng, n_batch) for _ in range(n_steps)]

        t_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        m_tokens = t_tokens.copy()
        t_lp = np.zeros(n_batch, dtype=np.float32)
        m_lp = t_lp.copy()

        for step, logits_np in enumerate(all_logits):
            t_tokens, t_done, t_lp = run_torch_step(
                torch_dec, t_tokens, logits_np, t_lp
            )
            m_tokens, m_done, m_lp = run_mlx_step(mlx_dec, m_tokens, logits_np, m_lp)
            assert t_done == m_done, f"Step {step}: completed mismatch"
            np.testing.assert_array_equal(
                t_tokens[:, -1],
                m_tokens[:, -1],
                err_msg=f"Step {step}: next tokens differ",
            )
            np.testing.assert_allclose(
                t_lp,
                m_lp,
                atol=1e-5,
                err_msg=f"Step {step}: sum_logprobs differ",
            )

        assert torch_inf.rearrange_log == mlx_inf.rearrange_log


class TestBatching:
    """Audios decoded in one batch must not affect each other."""

    def test_batch_matches_each_audio_alone(self, rng):
        beam_size, n_audio, n_steps = 3, 2, 6
        n_batch = n_audio * beam_size
        all_logits = [make_logits_np(rng, n_batch) for _ in range(n_steps)]
        # EOT wins in a few slots mid-search, so the audios finish candidates unevenly
        all_logits[2][0, EOT] = 10.0
        all_logits[3][beam_size + 1, EOT] = 10.0
        all_logits[4][1, EOT] = 10.0

        def decode(rows: slice) -> dict[int, dict[tuple[int, ...], float]]:
            decoder = BeamSearchDecoder(beam_size, EOT, MlxInference(), None)
            decoder.reset()
            tokens = np.tile(PREFIX, (rows.stop - rows.start, 1)).astype(np.int32)
            lp = np.zeros(len(tokens), dtype=np.float32)
            for logits_np in all_logits:
                tokens, _, lp = run_mlx_step(decoder, tokens, logits_np[rows], lp)
            n = len(tokens) // beam_size
            fin_tok, fin_sc = decoder.finalize(
                mx.array(tokens.reshape(n, beam_size, -1)),
                mx.array(lp.reshape(n, beam_size)),
            )
            mx.eval(fin_tok, fin_sc)
            return {
                i: extract_finalize_results(
                    np.array(fin_tok), np.array(fin_sc), i, from_torch=False
                )
                for i in range(n)
            }

        batched = decode(slice(0, n_batch))
        for i in range(n_audio):
            (alone,) = decode(slice(i * beam_size, (i + 1) * beam_size)).values()
            assert batched[i].keys() == alone.keys(), f"Audio {i}: sequences differ"
            for seq, score in alone.items():
                np.testing.assert_allclose(batched[i][seq], score, atol=1e-6)


class TestEotHandling:
    """Verify EOT freezing and early completion."""

    def test_eot_mid_sequence(self, rng):
        """Force EOT on one beam at step 1, verify frozen afterward."""
        beam_size = 3
        n_batch = 1 * beam_size

        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size)

        t_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        m_tokens = t_tokens.copy()
        t_lp = np.zeros(n_batch, dtype=np.float32)
        m_lp = t_lp.copy()

        # Step 0: normal
        logits0 = make_logits_np(rng, n_batch)
        t_tokens, _, t_lp = run_torch_step(torch_dec, t_tokens, logits0, t_lp)
        m_tokens, _, m_lp = run_mlx_step(mlx_dec, m_tokens, logits0, m_lp)

        # Step 1: spike EOT for beam slot 0
        logits1 = make_logits_np(rng, n_batch, spiky_tokens={(0, EOT): 100.0})
        t_tokens, _, t_lp = run_torch_step(torch_dec, t_tokens, logits1, t_lp)
        m_tokens, _, m_lp = run_mlx_step(mlx_dec, m_tokens, logits1, m_lp)

        assert len(torch_dec.finished_sequences[0]) >= 1
        assert len(mlx_dec.finished_sequences[0]) >= 1

        # Steps 2-3: continue, verify agreement persists
        for _ in range(2):
            logits = make_logits_np(rng, n_batch)
            t_tokens, t_done, t_lp = run_torch_step(torch_dec, t_tokens, logits, t_lp)
            m_tokens, m_done, m_lp = run_mlx_step(mlx_dec, m_tokens, logits, m_lp)
            assert t_done == m_done
            np.testing.assert_array_equal(t_tokens[:, -1], m_tokens[:, -1])
            np.testing.assert_allclose(t_lp, m_lp, atol=1e-5)

    def test_all_beams_eot_immediately(self, rng):
        """All beams emit EOT on step 0.

        When all beams share an identical prefix (as at step 0), the dict-based
        decoder deduplicates ``tuple(prefix + [EOT])`` into a single dict
        entry.  With beam_size=3 and max_candidates=3, one entry < 3 means
        ``completed=False``.

        This only affects how early the search declares completion, not the
        sequences or scores produced.  In real Whisper, the ``no_speech_prob``
        check handles silent segments before beam search results matter.
        """
        beam_size = 3
        n_batch = 1 * beam_size

        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size)

        tokens_np = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        spikes = {(b, EOT): 100.0 for b in range(n_batch)}
        logits_np = make_logits_np(rng, n_batch, spiky_tokens=spikes)
        sum_lp = np.zeros(n_batch, dtype=np.float32)

        _, t_done, _ = run_torch_step(torch_dec, tokens_np, logits_np, sum_lp)
        _, m_done, _ = run_mlx_step(mlx_dec, tokens_np, logits_np, sum_lp)

        # Torch (dict-based) returns completed=False due to dedup: 3 identical
        # beams collapse to 1 unique sequence, which is < max_candidates (3).
        assert t_done is False
        assert m_done is False, "Dict decoder should match torch (dedup)"


class TestFinalize:
    """Compare finalize output after a short decoding run.

    Scores are compared with tolerance (``atol=1e-4``) rather than exactly.
    Torch's ``F.log_softmax`` is a fused kernel that keeps intermediates in
    registers, while MLX computes ``logits - logsumexp(logits)`` in two
    separate graph nodes with an extra float32 rounding.  This introduces
    ~3e-6 drift per step, accumulating to ~1e-5 over 4 steps.  Within a
    real Whisper segment (max 224 steps), worst-case drift is ~6.7e-4 —
    still well below the typical score gap between beam candidates (0.1-1.0)
    and therefore cannot affect beam ranking or transcription output.
    """

    def _run_to_finalize(
        self,
        rng,
        beam_size: int,
        n_audio: int,
        n_steps: int,
        patience: float | None = None,
    ):
        n_batch = n_audio * beam_size
        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size, patience)

        all_logits = [make_logits_np(rng, n_batch) for _ in range(n_steps)]

        t_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        m_tokens = t_tokens.copy()
        t_lp = np.zeros(n_batch, dtype=np.float32)
        m_lp = t_lp.copy()

        for logits_np in all_logits:
            t_tokens, _, t_lp = run_torch_step(torch_dec, t_tokens, logits_np, t_lp)
            m_tokens, _, m_lp = run_mlx_step(mlx_dec, m_tokens, logits_np, m_lp)

        # Reshape to (n_audio, beam_size, seq_len) for finalize.
        t_3d = t_tokens.reshape(n_audio, beam_size, -1)
        m_3d = m_tokens.reshape(n_audio, beam_size, -1)
        t_lp_2d = t_lp.reshape(n_audio, beam_size)
        m_lp_2d = m_lp.reshape(n_audio, beam_size)

        # Torch finalize
        t_fin_tok, t_fin_sc = torch_dec.finalize(
            torch.tensor(t_3d, dtype=torch.long),
            torch.tensor(t_lp_2d, dtype=torch.float32),
        )

        # MLX finalize
        m_fin_tok_mx, m_fin_sc_mx = mlx_dec.finalize(mx.array(m_3d), mx.array(m_lp_2d))
        mx.eval(m_fin_tok_mx, m_fin_sc_mx)
        m_fin_tok_np = np.array(m_fin_tok_mx)
        m_fin_sc_np = np.array(m_fin_sc_mx)

        return (t_fin_tok, t_fin_sc), (m_fin_tok_np, m_fin_sc_np)

    def test_finalize_no_eot_during_search(self, rng):
        """No beam finishes during search — finalize must drain all beams."""
        (t_tok, t_sc), (m_tok, m_sc) = self._run_to_finalize(
            rng, beam_size=3, n_audio=1, n_steps=3
        )

        assert_finalize_match(t_tok, t_sc, m_tok, m_sc, audio_idx=0)

    def test_finalize_two_audios(self, rng):
        (t_tok, t_sc), (m_tok, m_sc) = self._run_to_finalize(
            rng, beam_size=2, n_audio=2, n_steps=4
        )

        for i in range(2):
            assert_finalize_match(t_tok, t_sc, m_tok, m_sc, audio_idx=i)


class TestPatience:
    """Verify patience > 1 accumulates more candidates before completing."""

    def test_patience_2_delays_completion(self, rng):
        beam_size = 2
        n_batch = 1 * beam_size

        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size, patience=2.0)
        assert torch_dec.max_candidates == 4
        assert mlx_dec.max_candidates == 4

        tokens_np = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        sum_lp = np.zeros(n_batch, dtype=np.float32)

        spikes = {(0, EOT): 100.0}
        logits_np = make_logits_np(rng, n_batch, spiky_tokens=spikes)

        _, t_done, _ = run_torch_step(torch_dec, tokens_np, logits_np, sum_lp)
        _, m_done, _ = run_mlx_step(mlx_dec, tokens_np, logits_np, sum_lp)

        assert t_done is False
        assert m_done is False


class TestBeamSizeOne:
    """beam_size=1 should degenerate to greedy-like behavior."""

    def test_matches_argmax(self, rng):
        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size=1)

        tokens_np = np.array([PREFIX], dtype=np.int32)
        logits_np = make_logits_np(rng, 1)
        sum_lp = np.zeros(1, dtype=np.float32)

        t_tok, _, t_lp = run_torch_step(torch_dec, tokens_np, logits_np, sum_lp)
        m_tok, _, m_lp = run_mlx_step(mlx_dec, tokens_np, logits_np, sum_lp)

        np.testing.assert_array_equal(t_tok[:, -1], m_tok[:, -1])
        np.testing.assert_allclose(t_lp, m_lp, atol=1e-5)


class TestKvCacheRearrangement:
    """Verify identical KV cache rearrangements across multiple steps."""

    def test_rearrange_log_matches(self, rng):
        beam_size = 3
        n_batch = 1 * beam_size
        n_steps = 5

        torch_dec, mlx_dec, torch_inf, mlx_inf = _make_decoders(beam_size)
        all_logits = [make_logits_np(rng, n_batch) for _ in range(n_steps)]

        t_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        m_tokens = t_tokens.copy()
        t_lp = np.zeros(n_batch, dtype=np.float32)
        m_lp = t_lp.copy()

        for logits_np in all_logits:
            t_tokens, _, t_lp = run_torch_step(torch_dec, t_tokens, logits_np, t_lp)
            m_tokens, _, m_lp = run_mlx_step(mlx_dec, m_tokens, logits_np, m_lp)

        assert len(torch_inf.rearrange_log) == len(mlx_inf.rearrange_log) == n_steps
        for step, (t_idx, m_idx) in enumerate(
            zip(torch_inf.rearrange_log, mlx_inf.rearrange_log, strict=True)
        ):
            assert t_idx == m_idx, (
                f"Step {step}: rearrange indices differ: torch={t_idx}, mlx={m_idx}"
            )


class TestFullSequenceReconstruction:
    """After multi-step decoding + finalize, verify full sequences match."""

    def test_sequences_match_after_forced_eot(self, rng):
        """Force EOT on one beam mid-search, then finalize."""
        beam_size = 3
        n_audio = 1
        n_batch = n_audio * beam_size

        torch_dec, mlx_dec, _, _ = _make_decoders(beam_size)

        t_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int32)
        m_tokens = t_tokens.copy()
        t_lp = np.zeros(n_batch, dtype=np.float32)
        m_lp = t_lp.copy()

        # Step 0: normal
        logits0 = make_logits_np(rng, n_batch)
        t_tokens, _, t_lp = run_torch_step(torch_dec, t_tokens, logits0, t_lp)
        m_tokens, _, m_lp = run_mlx_step(mlx_dec, m_tokens, logits0, m_lp)

        # Step 1: force EOT on beam 1
        logits1 = make_logits_np(rng, n_batch, spiky_tokens={(1, EOT): 100.0})
        t_tokens, _, t_lp = run_torch_step(torch_dec, t_tokens, logits1, t_lp)
        m_tokens, _, m_lp = run_mlx_step(mlx_dec, m_tokens, logits1, m_lp)

        # Steps 2-3: normal
        for _ in range(2):
            logits = make_logits_np(rng, n_batch)
            t_tokens, _, t_lp = run_torch_step(torch_dec, t_tokens, logits, t_lp)
            m_tokens, _, m_lp = run_mlx_step(mlx_dec, m_tokens, logits, m_lp)

        # Finalize
        t_3d = t_tokens.reshape(n_audio, beam_size, -1)
        m_3d = m_tokens.reshape(n_audio, beam_size, -1)
        t_lp_2d = t_lp.reshape(n_audio, beam_size)
        m_lp_2d = m_lp.reshape(n_audio, beam_size)

        t_fin_tok, t_fin_sc = torch_dec.finalize(
            torch.tensor(t_3d, dtype=torch.long),
            torch.tensor(t_lp_2d, dtype=torch.float32),
        )
        m_fin_tok_mx, m_fin_sc_mx = mlx_dec.finalize(mx.array(m_3d), mx.array(m_lp_2d))
        mx.eval(m_fin_tok_mx, m_fin_sc_mx)

        assert_finalize_match(
            t_fin_tok,
            t_fin_sc,
            np.array(m_fin_tok_mx),
            np.array(m_fin_sc_mx),
            audio_idx=0,
        )
