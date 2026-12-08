"""Equivalence tests: transformers 5.12.1 `_beam_search` vs MLX TFBeamSearchDecoder.

The reference is a verbatim torch transcription of the beam-search helpers
from transformers 5.12.1 (``transformers/generation/utils.py``), driven by a
small loop that mirrors ``_beam_search``'s per-step flow (c-g) with logits
fed from outside instead of a model. The helpers are copied, not imported,
so the test pins the 5.12.1 semantics regardless of which transformers
version happens to be installed.

Stopping criteria are transcribed from
``transformers/generation/stopping_criteria.py``: a candidate hits a
stopping criterion when its new token is EOS (``EosTokenCriteria``, single
eos id) or the candidate length reaches ``max_length``
(``MaxLengthCriteria``, ``cur_len >= max_length`` on sequences sliced to
``cur_len + 1`` tokens).

Run with:
    pytest test_tf_beam_equivalence.py -v
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mlx_beamwhisper.decoding import (
    BeamSearchDecoder,
    DecodingOptions,
    DecodingTask,
    MaximumLikelihoodRanker,
    PresortedRanker,
    TFBeamSearchDecoder,
)


# Whisper special token ids (multilingual, 99 languages); see
# test_beam_equivalence.py for the full layout.
EOT = 50257
VOCAB_SIZE = 51865
PREFIX = [50258, 50259, 50359, 50363]  # SOT, <|en|>, <|transcribe|>, <|notimestamps|>


# ---------------------------------------------------------------------------
# Reference: verbatim copies of transformers 5.12.1's beam-search helpers
# (transformers/generation/utils.py)
# ---------------------------------------------------------------------------


class TorchTFBeamSearch:
    """Reference driver around the verbatim 5.12.1 helpers.

    Holds the same per-loop tensors as ``_beam_search`` (running sequences,
    finalized slots, heuristic flag) and applies the same step order:
    top-K pool -> stopping criteria -> running beams -> finalized update ->
    early-stop heuristic -> loop condition.
    """

    def __init__(
        self,
        num_beams: int,
        prompt: list[int],
        vocab_size: int = VOCAB_SIZE,
        *,
        batch_size: int = 1,
        length_penalty: float = 1.0,
        max_length: int = 448,
        n_steps: int = 16,
    ):
        self.num_beams = num_beams
        self.batch_size = batch_size
        self.vocab_size = vocab_size
        self.eos = EOT
        self.length_penalty = length_penalty
        self.max_length = max_length

        # Same values as `_beam_search` step 1: a single eos token id means
        # beams_to_keep = max(2, 1 + 1) * num_beams = 2 * num_beams.
        self.beams_to_keep = max(2, 1 + 1) * num_beams
        self.top_num_beam_mask = torch.cat(
            (
                torch.ones((num_beams), dtype=torch.bool),
                torch.zeros((self.beams_to_keep - num_beams), dtype=torch.bool),
            ),
            dim=0,
        )

        # Step 3: init running tensors and static-shaped placeholders. The
        # sequence tensors are allocated to cover both max_length and the
        # planned number of steps (upstream allocates max_length).
        self.decoder_prompt_len = len(prompt)
        self.cur_len = self.decoder_prompt_len
        alloc_len = max(max_length, self.decoder_prompt_len + n_steps + 2)

        input_ids = torch.tile(
            torch.tensor(prompt, dtype=torch.long), (batch_size * num_beams, 1)
        )
        output_fill_value = self.eos  # pad_token_id or eos_token_id[0]
        running_sequences = torch.full(
            (batch_size, num_beams, alloc_len),
            fill_value=output_fill_value,
            dtype=torch.int64,
        )
        running_sequences[:, :, : self.cur_len] = self._unflatten_beam_dim(
            input_ids, batch_size, num_beams
        )
        self.running_sequences = running_sequences
        self.sequences = running_sequences.detach().clone()

        self.running_beam_scores = torch.zeros(
            (batch_size, num_beams), dtype=torch.float
        )
        self.running_beam_scores[:, 1:] = -1e9
        self.beam_scores = torch.full(
            (batch_size, num_beams), fill_value=-1e9, dtype=torch.float
        )

        self.is_sent_finished = torch.zeros((batch_size, num_beams), dtype=torch.bool)
        self.unsatisfied = torch.ones((batch_size, 1), dtype=torch.bool)

        self.running_beam_indices = torch.full(
            (batch_size, num_beams, alloc_len - self.decoder_prompt_len),
            fill_value=-1,
            dtype=torch.int32,
        )
        self.beam_indices = self.running_beam_indices.detach().clone()

        self.has_unfinished = True

    # --- verbatim helpers (transformers 5.12.1) ---------------------------

    @staticmethod
    def _flatten_beam_dim(tensor: torch.Tensor) -> torch.Tensor:
        """[batch_size, num_beams, ...] -> [batch_size * num_beams, ...]"""
        shape = list(tensor.shape)
        return torch.reshape(tensor, [shape[0] * shape[1], *shape[2:]])

    @staticmethod
    def _unflatten_beam_dim(
        tensor: torch.Tensor, batch_size: int, num_beams: int
    ) -> torch.Tensor:
        """[batch_size * num_beams, ...] -> [batch_size, num_beams, ...]"""
        shape = list(tensor.shape)
        return torch.reshape(tensor, [batch_size, num_beams, *shape[1:]])

    @staticmethod
    def _gather_beams(tensor: torch.Tensor, beam_indices: torch.Tensor) -> torch.Tensor:
        """
        Gathers the beam slices indexed by beam_indices into new beam array.

        Args:
            tensor (`torch.Tensor`): A tensor containing data to be gathered. The tensor is a 2D or a 3D tensor
            with the two first dimensions depicting the batch and the beam dimensions.
            beam_indices (`torch.Tensor` of shape `(batch_size, num_beams_to_select)`): The indices of the beams to
            select .

        Returns:
            A tensor with the selected beams
        """
        # `take_along_dim` requires its indices arg to have the same number of dims as `input`
        while len(beam_indices.shape) < len(tensor.shape):
            beam_indices = beam_indices.unsqueeze(-1)
        return torch.take_along_dim(input=tensor, indices=beam_indices, dim=1)

    @staticmethod
    def _check_early_stop_heuristic(
        is_early_stop_heuristic_unsatisfied: torch.Tensor,
        running_beam_scores: torch.Tensor,
        beam_scores: torch.Tensor,
        is_sent_finished: torch.Tensor,
        cur_len: int,
        max_length: int,
        decoder_prompt_len: int,
        early_stopping: bool | str,
        length_penalty: float,
    ):
        """
        Determine whether early stopping is possible by checking if the best possible score of running beams
        could still improve upon the finished ones.

        Mechanism:
        - Without a length penalty, beam scores typically decrease as more tokens are generated.
        So, if the *best possible* score from any running beam is already worse than the *worst* finished beam,
        we can safely stop early.
        - With a length penalty, scores may increase with longer sequences. In this case, we use heuristics
        to estimate the best possible score — though this estimate may not always be correct — and stop
        if no further improvement seems likely.

        We apply different heuristics depending on the value of `early_stopping`:
        1. `early_stopping == False`:
        -> Use a heuristic that assumes the best score comes from the current length minus the decoder prompt length.
        -> See detailed discussion: https://github.com/huggingface/transformers/pull/20901#issuecomment-1369845565

        2. `early_stopping == "never"`:
        -> Estimate the best score using either `max_length` or `cur_len`, depending on the sign of `length_penalty`.
        -> A positive length penalty favors longer sequences, so we use `max_length` in that case.

        NOTE: the canonical beam search implementation can be replicated with `early_stopping="never"` and
        `length_penalty=0.0`, which are NOT the default flags. The default behavior was empirically found to produce
        better sequences (prior to 2022), and changing it is BC breaking.
        """
        if early_stopping == "never" and length_penalty > 0.0:
            best_hypothetical_length = max_length - decoder_prompt_len
        else:
            best_hypothetical_length = cur_len - decoder_prompt_len
        best_possible_running_score = running_beam_scores[:, :1] / (
            best_hypothetical_length**length_penalty
        )
        worst_finished_score = torch.where(
            is_sent_finished, torch.min(beam_scores, dim=1, keepdim=True)[0], -1.0e9
        )
        return is_early_stop_heuristic_unsatisfied & torch.any(
            best_possible_running_score > worst_finished_score, dim=-1, keepdim=True
        )

    @staticmethod
    def _beam_search_has_unfinished_sequences(
        is_early_stop_heuristic_unsatisfied: torch.Tensor,
        is_sent_finished: torch.Tensor,
        next_token_hits_stopping_criteria: torch.Tensor,
        early_stopping: bool | str,
    ):
        """
        Beam Search stopping condition -- halts the generation loop if any of these conditions becomes False
        """
        # a. Can the open beams improve the top completed scores?
        improvement_possible = torch.any(is_early_stop_heuristic_unsatisfied)

        # b. Is there still a beam without fully completed sequences? This is only relevant if early_stopping is
        # enabled, where we want to finish as soon as all beams have a completed sequence.
        exists_open_beam = ~(torch.all(is_sent_finished) & (early_stopping is True))

        # c. Have we hit a stopping criteria with all running sequences and have no way to continue? e.g. we have
        # reached `max_length``
        valid_continuations = ~torch.all(next_token_hits_stopping_criteria)

        return improvement_possible & exists_open_beam & valid_continuations

    def _get_top_k_continuations(
        self,
        accumulated_log_probs: torch.Tensor,
        running_sequences: torch.Tensor,
        running_beam_indices: torch.Tensor,
        cur_len: int,
        decoder_prompt_len: int,
        do_sample: bool,
        beams_to_keep: int,
        num_beams: int,
        vocab_size: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get top-K continuations given the accumulated log probs on the next token.

        A few notes to understand what's going on:
        1. Each item in batch has `num_beams` * `vocab_size` candidate continuations. For each item, get the
        top K [K = (number of EOS tokens + 1) * `num_beams`] candidates with the highest accumulated
        log-probabilities, or sample them without replacement using the accumulated scores
        2. We gather the top K (as opposed to `num_beams`, or any number lower than K) here so that we have at
        least `num_beams` sequences remaining to continue the live beam search.
        3. Note that other stopping criteria might result in impossible to continue beams, i.e. all continuations
        selected in this step hit the stopping criteria.
        """

        # Gather the top K scores from _all_ beams.
        if do_sample:
            topk_indices = torch.multinomial(
                nn.functional.softmax(accumulated_log_probs, dim=-1),
                num_samples=beams_to_keep,
            )
            topk_log_probs = torch.gather(
                input=accumulated_log_probs, dim=1, index=topk_indices
            )
        else:
            topk_log_probs, topk_indices = torch.topk(
                accumulated_log_probs, k=beams_to_keep
            )

        # Gather K top beams, recover the beam index by floor division and token id by modulo division
        topk_current_beam_indices = topk_indices // vocab_size
        topk_running_beam_indices = self._gather_beams(
            running_beam_indices, topk_current_beam_indices
        )
        topk_running_sequences = self._gather_beams(
            running_sequences, topk_current_beam_indices
        )
        topk_ids = topk_indices % vocab_size

        # Update sequences for the K top-k new sequences.
        topk_running_sequences[:, :, cur_len] = topk_ids

        # we want to store the beam indices with batch information -> real beam index = beam index % num beams
        batch_offset = (
            torch.arange(batch_size, device=topk_ids.device).view(-1, 1) * num_beams
        )
        batch_modified_indices = topk_current_beam_indices + batch_offset
        topk_running_beam_indices[:, :, cur_len - decoder_prompt_len] = (
            batch_modified_indices
        )

        return topk_log_probs, topk_running_sequences, topk_running_beam_indices

    def _get_running_beams_for_next_iteration(
        self,
        topk_log_probs: torch.Tensor,
        topk_running_sequences: torch.Tensor,
        topk_running_beam_indices: torch.Tensor,
        next_token_hits_stopping_criteria: torch.Tensor,
        num_beams: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Given the top-K continuations, their scores, and whether they hit a stopping criteria, select the
        best non-finished beams to continue beam search in the next iteration.
        """
        # To prevent these just finished sequences from being used in subsequent iterations, set their log probs
        # to a very large negative value
        topk_running_log_probs = (
            topk_log_probs
            + next_token_hits_stopping_criteria.to(torch.float32) * -1.0e9
        )

        next_topk_indices = torch.topk(topk_running_log_probs, k=num_beams)[1]
        running_sequences = self._gather_beams(
            topk_running_sequences, next_topk_indices
        )
        running_beam_scores = self._gather_beams(
            topk_running_log_probs, next_topk_indices
        )
        running_beam_indices = self._gather_beams(
            topk_running_beam_indices, next_topk_indices
        )
        return running_sequences, running_beam_scores, running_beam_indices

    def _update_finished_beams(
        self,
        sequences: torch.Tensor,
        topk_running_sequences: torch.Tensor,
        beam_scores: torch.Tensor,
        topk_log_probs: torch.Tensor,
        beam_indices: torch.Tensor,
        topk_running_beam_indices: torch.Tensor,
        is_early_stop_heuristic_unsatisfied: torch.Tensor,
        is_sent_finished: torch.Tensor,
        next_token_hits_stopping_criteria: torch.Tensor,
        top_num_beam_mask: torch.Tensor,
        num_beams: int,
        cur_len: int,
        decoder_prompt_len: int,
        length_penalty: float,
        early_stopping: bool | str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Updates the finished beams if (and only if) there are new completed sequences that have a higher score than
        the current finished sequences.
        """
        # Only the top `num_beam` sequences can be considered for the final returned sequences. Remember: the
        # remaining sequences only exist as a backup to ensure that we have at least `num_beams` sequences to
        # continue.
        did_top_num_beams_just_finished = (
            next_token_hits_stopping_criteria & top_num_beam_mask[None, :]
        )

        # Further process topk logits for the finished beams
        # - add length penalty
        topk_log_probs = topk_log_probs / (
            (cur_len + 1 - decoder_prompt_len) ** length_penalty
        )
        # - make sure no scores can be added anymore if beam is full and early stopping is on
        beams_in_batch_are_full = torch.all(
            is_sent_finished, axis=-1, keepdims=True
        ) & (early_stopping is True)
        topk_log_probs += beams_in_batch_are_full.to(torch.float32) * -1.0e9
        # - make sure no scores can be added anymore if improvement is not possible
        topk_log_probs += (~is_early_stop_heuristic_unsatisfied).to(
            torch.float32
        ) * -1.0e9

        # - make sure still running sequences cannot be chosen as finalized beam
        topk_log_probs += (~did_top_num_beams_just_finished) * -1.0e9

        # Get finalized  `num_beam` sequences for the next generation step -- combine the previous finalized
        # data with the new finalized sequences (if any, non-finalized sequences have a very large negative score
        # in this step), and keep the best `num_beams` sequences.
        merged_sequences = torch.cat((sequences, topk_running_sequences), dim=1)
        merged_scores = torch.cat((beam_scores, topk_log_probs), dim=1)
        merged_beam_indices = torch.cat(
            (beam_indices, topk_running_beam_indices), dim=1
        )
        merged_is_sent_finished = torch.cat(
            (is_sent_finished, did_top_num_beams_just_finished), dim=1
        )
        topk_merged_indices = torch.topk(merged_scores, k=num_beams)[1]
        sequences = self._gather_beams(merged_sequences, topk_merged_indices)
        beam_scores = self._gather_beams(merged_scores, topk_merged_indices)
        beam_indices = self._gather_beams(merged_beam_indices, topk_merged_indices)
        is_sent_finished = self._gather_beams(
            merged_is_sent_finished, topk_merged_indices
        )
        return sequences, beam_scores, beam_indices, is_sent_finished

    # --- driver loop --------------------------------------------------------

    def step(self, logits_np: np.ndarray) -> None:
        """One iteration of the `_beam_search` loop (steps b-g), no logits processors."""
        logits = torch.tensor(logits_np, dtype=torch.float32)
        cur_len = self.cur_len

        # b. log probs + accumulated running scores, flattened per batch item
        log_probs = F.log_softmax(logits, dim=-1)
        log_probs = self._unflatten_beam_dim(log_probs, self.batch_size, self.num_beams)
        log_probs = log_probs + self.running_beam_scores[:, :, None]
        log_probs = torch.reshape(
            log_probs, (self.batch_size, self.num_beams * self.vocab_size)
        )

        # c. top-K continuations
        topk_log_probs, topk_running_sequences, topk_running_beam_indices = (
            self._get_top_k_continuations(
                accumulated_log_probs=log_probs,
                running_sequences=self.running_sequences,
                running_beam_indices=self.running_beam_indices,
                cur_len=cur_len,
                decoder_prompt_len=self.decoder_prompt_len,
                do_sample=False,
                beams_to_keep=self.beams_to_keep,
                num_beams=self.num_beams,
                vocab_size=self.vocab_size,
                batch_size=self.batch_size,
            )
        )

        # d. stopping criteria on the candidates: EosTokenCriteria (single eos
        # id, checks the last token) | MaxLengthCriteria (sequence length
        # cur_len + 1 >= max_length)
        next_token_hits = (
            topk_running_sequences[:, :, cur_len] == self.eos
        ) | torch.tensor(cur_len + 1 >= self.max_length)

        # e. running beams for the next iteration
        (
            self.running_sequences,
            self.running_beam_scores,
            self.running_beam_indices,
        ) = self._get_running_beams_for_next_iteration(
            topk_log_probs=topk_log_probs,
            topk_running_sequences=topk_running_sequences,
            topk_running_beam_indices=topk_running_beam_indices,
            next_token_hits_stopping_criteria=next_token_hits,
            num_beams=self.num_beams,
        )

        # f. update the finalized slots
        self.sequences, self.beam_scores, self.beam_indices, self.is_sent_finished = (
            self._update_finished_beams(
                sequences=self.sequences,
                topk_running_sequences=topk_running_sequences,
                beam_scores=self.beam_scores,
                topk_log_probs=topk_log_probs,
                beam_indices=self.beam_indices,
                topk_running_beam_indices=topk_running_beam_indices,
                is_early_stop_heuristic_unsatisfied=self.unsatisfied,
                is_sent_finished=self.is_sent_finished,
                next_token_hits_stopping_criteria=next_token_hits,
                top_num_beam_mask=self.top_num_beam_mask,
                num_beams=self.num_beams,
                cur_len=cur_len,
                decoder_prompt_len=self.decoder_prompt_len,
                length_penalty=self.length_penalty,
                early_stopping=False,
            )
        )

        # g. early-stop heuristic + loop condition
        self.cur_len = cur_len + 1
        self.unsatisfied = self._check_early_stop_heuristic(
            is_early_stop_heuristic_unsatisfied=self.unsatisfied,
            running_beam_scores=self.running_beam_scores,
            beam_scores=self.beam_scores,
            is_sent_finished=self.is_sent_finished,
            cur_len=self.cur_len,
            max_length=self.max_length,
            decoder_prompt_len=self.decoder_prompt_len,
            early_stopping=False,
            length_penalty=self.length_penalty,
        )
        self.has_unfinished = bool(
            self._beam_search_has_unfinished_sequences(
                self.unsatisfied, self.is_sent_finished, next_token_hits, False
            )
        )

    # --- extraction helpers --------------------------------------------------

    def running_flat(self) -> np.ndarray:
        """Running beams' full sequences, flat ``(batch_size * num_beams, cur_len)``."""
        flat = self._flatten_beam_dim(self.running_sequences[:, :, : self.cur_len])
        return flat.numpy()

    def running_scores_flat(self) -> np.ndarray:
        return self._flatten_beam_dim(self.running_beam_scores).numpy()

    def finalized_items(self) -> list[list[tuple[tuple[int, ...], float]]]:
        """Finalized ``(sequence, normalized_score)`` per batch item, best first.

        The finalized slots come back from topk sorted descending; slots that
        were never finalized hold the -1e9 fill and are skipped. Sequence
        length is recovered from the beam-index history, as upstream does in
        its output preparation.
        """
        out = []
        for b in range(self.batch_size):
            items = []
            for j in range(self.num_beams):
                if not bool(self.is_sent_finished[b, j]):
                    continue
                gen_len = int((self.beam_indices[b, j] >= 0).sum())
                seq = tuple(
                    self.sequences[b, j, : self.decoder_prompt_len + gen_len].tolist()
                )
                items.append((seq, float(self.beam_scores[b, j])))
            out.append(items)
        return out

    @property
    def completed(self) -> bool:
        return not self.has_unfinished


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
# Helpers
# ---------------------------------------------------------------------------


def make_logits_np(
    rng: np.random.Generator,
    n_batch: int,
    vocab_size: int = VOCAB_SIZE,
    *,
    spiky_tokens: dict[tuple[int, int], float] | None = None,
) -> np.ndarray:
    """Random logits, optionally spiking specific ``(batch_idx, token_id)``."""
    logits = rng.standard_normal((n_batch, vocab_size)).astype(np.float32)
    if spiky_tokens:
        for (b, t), val in spiky_tokens.items():
            logits[b, t] = val
    return logits


def run_mlx_step(
    decoder: TFBeamSearchDecoder,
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


def assert_scores_close(ref: np.ndarray, mlx: np.ndarray, atol: float = 1e-4) -> None:
    """Compare running scores, tolerating the -1e9 finished-beam mask.

    Real (unmasked) scores are compared tightly. Masked scores are ``-1e9 +
    small``; the fp32 rounding of the 1e9 constant itself differs by up to
    one ulp (~64 at that magnitude) between torch and numpy, so only the
    magnitude is checked there.
    """
    ref = np.asarray(ref, dtype=np.float64)
    mlx = np.asarray(mlx, dtype=np.float64)
    assert ref.shape == mlx.shape, f"score shapes differ: {ref.shape} vs {mlx.shape}"
    real = ref > -1e8
    np.testing.assert_allclose(ref[real], mlx[real], rtol=0, atol=atol)
    if (~real).any():
        assert np.all(np.abs(mlx[~real] - ref[~real]) < 256.0), (
            f"masked scores differ: {ref[~real]} vs {mlx[~real]}"
        )


def assert_finalized_match(
    ref_items: list[tuple[tuple[int, ...], float]],
    mlx_finished: list[tuple[tuple[int, ...], float, float]],
    audio_idx: int = 0,
    atol: float = 1e-4,
) -> None:
    """Compare finalized sets including slot order (slot 0 = best)."""
    ref_seqs = [seq for seq, _ in ref_items]
    mlx_seqs = [seq for seq, _, _ in mlx_finished]
    assert ref_seqs == mlx_seqs, (
        f"Audio {audio_idx}: finalized sequences differ\n"
        f"  reference: {ref_seqs}\n"
        f"  mlx:       {mlx_seqs}"
    )
    ref_scores = np.array([score for _, score in ref_items])
    mlx_scores = np.array([norm for _, norm, _ in mlx_finished])
    np.testing.assert_allclose(
        ref_scores,
        mlx_scores,
        rtol=0,
        atol=atol,
        err_msg=f"Audio {audio_idx}: finalized scores differ",
    )


def make_pair(beam_size: int, *, max_length: int = 448, batch_size: int = 1):
    """Create a matched reference + MLX decoder pair with mock inference."""
    ref = TorchTFBeamSearch(
        beam_size, PREFIX, batch_size=batch_size, max_length=max_length
    )
    mlx_inf = MlxInference()
    mlx = TFBeamSearchDecoder(
        beam_size, EOT, mlx_inf, len(PREFIX), max_length=max_length
    )
    mlx.reset()
    return ref, mlx, mlx_inf


@pytest.fixture()
def rng():
    return np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Step-by-step equivalence against the verbatim reference
# ---------------------------------------------------------------------------


class TestStepEquivalence:
    """Feed identical logits to both implementations, compare every step."""

    def test_random_logits_beam5(self, rng):
        """Eight steps of random logits, one audio: pool, running, scores agree."""
        beam_size = 5
        ref, mlx, _ = make_pair(beam_size)
        n_batch = beam_size

        m_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int64)
        m_lp = np.zeros(n_batch, dtype=np.float32)

        for step in range(8):
            logits = make_logits_np(rng, n_batch)
            ref.step(logits)
            m_tokens, m_done, m_lp = run_mlx_step(mlx, m_tokens, logits, m_lp)

            assert ref.completed == m_done, f"step {step}: completed mismatch"
            np.testing.assert_array_equal(
                ref.running_flat(),
                m_tokens,
                err_msg=f"step {step}: running tokens differ",
            )
            assert_scores_close(ref.running_scores_flat(), m_lp)
            assert_finalized_match(ref.finalized_items()[0], mlx.finished_sequences[0])

    def test_random_logits_two_audios_beam3(self, rng):
        beam_size = 3
        ref, mlx, _ = make_pair(beam_size, batch_size=2)
        n_batch = 2 * beam_size

        m_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int64)
        m_lp = np.zeros(n_batch, dtype=np.float32)

        for step in range(6):
            logits = make_logits_np(rng, n_batch)
            ref.step(logits)
            m_tokens, m_done, m_lp = run_mlx_step(mlx, m_tokens, logits, m_lp)

            assert ref.completed == m_done, f"step {step}: completed mismatch"
            np.testing.assert_array_equal(
                ref.running_flat(),
                m_tokens,
                err_msg=f"step {step}: running tokens differ",
            )
            assert_scores_close(ref.running_scores_flat(), m_lp)
            ref_fin = ref.finalized_items()
            for i in range(2):
                assert_finalized_match(
                    ref_fin[i], mlx.finished_sequences[i], audio_idx=i
                )

    def test_eos_mid_search_stops_together(self, rng):
        """Spike EOS on all beams: both finalize a full set and stop the same step."""
        beam_size = 3
        ref, mlx, _ = make_pair(beam_size)
        n_batch = beam_size

        m_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int64)
        m_lp = np.zeros(n_batch, dtype=np.float32)

        steps = [
            make_logits_np(rng, n_batch),
            make_logits_np(rng, n_batch),
            # every beam's best token is EOS, with a large spike so the
            # finalized scores dominate anything the running beams can reach
            make_logits_np(
                rng, n_batch, spiky_tokens={(b, EOT): 40.0 for b in range(n_batch)}
            ),
            make_logits_np(rng, n_batch),
            make_logits_np(rng, n_batch),
        ]

        stop_step = None
        for step, logits in enumerate(steps):
            ref.step(logits)
            m_tokens, m_done, m_lp = run_mlx_step(mlx, m_tokens, logits, m_lp)
            assert ref.completed == m_done, f"step {step}: completed mismatch"
            np.testing.assert_array_equal(
                ref.running_flat(),
                m_tokens,
                err_msg=f"step {step}: running tokens differ",
            )
            assert_scores_close(ref.running_scores_flat(), m_lp)
            assert_finalized_match(ref.finalized_items()[0], mlx.finished_sequences[0])
            if m_done and stop_step is None:
                stop_step = step

        assert stop_step == 2, "search should stop on the all-EOS step"

    def test_closed_audio_stays_frozen(self, rng):
        """One audio closes its heuristic; the other keeps it open.

        The closed audio must add no new finalized candidates afterwards
        (TF masks them with -1e9), while the open audio keeps finalizing.
        """
        beam_size = 2
        ref, mlx, _ = make_pair(beam_size, batch_size=2)
        n_batch = 2 * beam_size

        m_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int64)
        m_lp = np.zeros(n_batch, dtype=np.float32)

        # audio 0 (flat beams 0-1) gets a full, dominant finalized set early
        eos0 = {(0, EOT): 40.0, (1, EOT): 40.0}
        # audio 1 (flat beams 2-3) never proposes EOS
        plan = [
            make_logits_np(rng, n_batch),
            make_logits_np(rng, n_batch, spiky_tokens=eos0),
            make_logits_np(rng, n_batch, spiky_tokens=eos0),
            make_logits_np(rng, n_batch, spiky_tokens=eos0),
            make_logits_np(rng, n_batch),
            make_logits_np(rng, n_batch),
        ]

        closed_at = None
        for step, logits in enumerate(plan):
            ref.step(logits)
            m_tokens, m_done, m_lp = run_mlx_step(mlx, m_tokens, logits, m_lp)

            assert ref.completed == m_done, f"step {step}: completed mismatch"
            np.testing.assert_array_equal(
                ref.running_flat(),
                m_tokens,
                err_msg=f"step {step}: running tokens differ",
            )
            assert_scores_close(ref.running_scores_flat(), m_lp)
            ref_fin = ref.finalized_items()
            for i in range(2):
                assert_finalized_match(
                    ref_fin[i], mlx.finished_sequences[i], audio_idx=i
                )

            if not mlx.heuristic_unsatisfied[0] and closed_at is None:
                closed_at = step
                frozen = [seq for seq, _, _ in mlx.finished_sequences[0]]

        assert closed_at is not None, "audio 0 should have closed its heuristic"
        # the closed audio's finalized set never changes afterwards
        assert [seq for seq, _, _ in mlx.finished_sequences[0]] == frozen

    def test_max_length_stops_and_finalizes(self, rng):
        """All candidates hit max_length: full finalized set, completed, no EOS."""
        beam_size = 3
        max_length = len(PREFIX) + 3
        ref, mlx, _ = make_pair(beam_size, max_length=max_length)
        n_batch = beam_size

        m_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int64)
        m_lp = np.zeros(n_batch, dtype=np.float32)

        for step in range(4):
            logits = make_logits_np(rng, n_batch)
            ref.step(logits)
            m_tokens, m_done, m_lp = run_mlx_step(mlx, m_tokens, logits, m_lp)

            assert ref.completed == m_done, f"step {step}: completed mismatch"
            np.testing.assert_array_equal(
                ref.running_flat(),
                m_tokens,
                err_msg=f"step {step}: running tokens differ",
            )
            ref_fin = ref.finalized_items()[0]
            assert_finalized_match(ref_fin, mlx.finished_sequences[0])

            if m_done:
                # finalized at the max-length step: beam_size candidates,
                # truncated sequences that do not end in EOS
                assert step == 2, "should complete exactly at max_length"
                assert len(mlx.finished_sequences[0]) == beam_size
                for seq, _, _ in mlx.finished_sequences[0]:
                    assert seq[-1] != EOT
                assert len(ref_fin) == beam_size
                break
        else:
            raise AssertionError("search never stopped at max_length")

    def test_kv_rearrange_matches(self, rng):
        """The source-beam indices feeding the KV reorder match every step."""
        beam_size = 3
        ref, mlx, mlx_inf = make_pair(beam_size)
        n_batch = beam_size

        m_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int64)
        m_lp = np.zeros(n_batch, dtype=np.float32)

        for step in range(4):
            logits = make_logits_np(rng, n_batch)
            ref.step(logits)
            m_tokens, _, m_lp = run_mlx_step(mlx, m_tokens, logits, m_lp)

            # the running beams are pool candidates in rank order, so the
            # reference's current-beam indices (batch-offset-stripped) are
            # the KV source indices
            ref_sources = ref.running_beam_indices[
                :, :, ref.cur_len - ref.decoder_prompt_len - 1
            ]
            ref_sources = (ref_sources % ref.num_beams).flatten().tolist()
            assert mlx_inf.rearrange_log[step] == ref_sources, (
                f"step {step}: sources differ"
            )


class TestFinalize:
    """Finalize output: candidates sorted best-first, raw scores preserved."""

    def test_finalize_picks_best_candidate(self, rng):
        """After an all-EOS stop, finalize returns candidates best-first and
        PresortedRanker selects slot 0 = the reference's best finalized."""
        beam_size = 3
        ref, mlx, _ = make_pair(beam_size)
        n_batch = beam_size

        m_tokens = np.tile(PREFIX, (n_batch, 1)).astype(np.int64)
        m_lp = np.zeros(n_batch, dtype=np.float32)

        for logits in [
            make_logits_np(rng, n_batch),
            make_logits_np(rng, n_batch),
            make_logits_np(
                rng, n_batch, spiky_tokens={(b, EOT): 40.0 for b in range(n_batch)}
            ),
        ]:
            ref.step(logits)
            m_tokens, m_done, m_lp = run_mlx_step(mlx, m_tokens, logits, m_lp)
        assert m_done

        m_3d = mx.array(m_tokens.reshape(1, beam_size, -1))
        m_lp_2d = mx.array(m_lp.reshape(1, beam_size))
        fin_tok, fin_sc = mlx.finalize(m_3d, m_lp_2d)
        mx.eval(fin_tok, fin_sc)
        fin_tok = np.array(fin_tok)
        fin_sc = np.array(fin_sc)

        assert fin_tok.shape[0] == 1 and fin_tok.shape[1] == beam_size

        ref_items = ref.finalized_items()[0]
        ranker = PresortedRanker()
        selected = ranker.rank([fin_tok[0].tolist()], [fin_sc[0].tolist()])
        assert selected == [0]

        # slot 0 is the reference's best finalized sequence, and the returned
        # score is its raw accumulated logprob
        best_seq, best_norm = ref_items[0]
        slot0 = fin_tok[0, 0].tolist()
        end = slot0.index(EOT) + 1
        assert tuple(slot0[:end]) == best_seq
        gen_len = len(best_seq) - len(PREFIX)
        np.testing.assert_allclose(
            float(fin_sc[0, 0]),
            best_norm * gen_len,
            rtol=0,
            atol=1e-3,
            err_msg="slot 0 raw score != normalized * gen_len",
        )


# ---------------------------------------------------------------------------
# Unit tests: the TF-specific rules, checked directly on a small vocabulary
# ---------------------------------------------------------------------------
# The unit scenarios use a 12-token vocabulary so every pool rank is crafted
# by hand. At step 0 the decoder overrides the accumulated scores to TF's
# init (beam 0 at 0, the rest at -1e9), so the running beams are beam 0's
# top tokens, in its logprob order.
SMALL_VOCAB = 12
SMALL_EOT = 11
SMALL_PROMPT = [1, 2, 3]


def small_decoder(beam_size: int) -> TFBeamSearchDecoder:
    dec = TFBeamSearchDecoder(
        beam_size, SMALL_EOT, MlxInference(), len(SMALL_PROMPT), max_length=448
    )
    dec.reset()
    return dec


def small_logits(preferences: list[dict[int, float]]) -> np.ndarray:
    """(len(preferences), SMALL_VOCAB) logits; every token defaults to -1000.

    ``preferences[i]`` maps token id -> logit for beam row i. The very low
    default keeps "junk" continuations (~-1010 logprob) far below the weak
    EOS candidates the scenarios need inside the pool's rank gate.
    """
    logits = np.full((len(preferences), SMALL_VOCAB), -1000.0, dtype=np.float32)
    for i, prefs in enumerate(preferences):
        for token, value in prefs.items():
            logits[i, token] = value
    return logits


def log_softmax_np(logits_row: np.ndarray) -> np.ndarray:
    return logits_row - np.log(np.exp(logits_row).sum())


def step0_logits() -> np.ndarray:
    """One shared distribution: token 4 strong, tokens 0 and 1 next.

    Running beams after this step, in order: token 4 (acc ~0), token 0 and
    token 1 (both acc ~-5.07, ordered by flat index).
    """
    return small_logits([{4: 5.0, 0: 0.0, 1: 0.0}] * 3)


class TestFinishedWithinTopNumBeams:
    """EOS candidates below pool rank num_beams must not be finalized."""

    def test_eos_below_rank_gate_not_finalized(self):
        mlx = small_decoder(3)
        tokens = np.tile(SMALL_PROMPT, (3, 1)).astype(np.int64)
        lp = np.zeros(3, dtype=np.float32)

        tokens, _, lp = run_mlx_step(mlx, tokens, step0_logits(), lp)

        # step 1: three non-EOS candidates (ranks 0-2) beat beam 1's EOS, so
        # the EOS candidate sits at pool rank 3 -- outside the rank gate
        logits1 = small_logits(
            [
                {5: 10.0},  # beam 0 (running token 4): acc ~0
                {6: 10.0, SMALL_EOT: 6.0},  # beam 1: EOS acc ~-9.1
                {7: 10.0},  # beam 2: acc ~-5.07
            ]
        )
        tokens, done, lp = run_mlx_step(mlx, tokens, logits1, lp)

        assert mlx.finished_sequences[0] == [], (
            "EOS at pool rank >= num_beams must not be finalized"
        )
        assert not done
        # running beams are the global top num_beams of the pool: beam 0's
        # token 5, beam 2's token 7 (acc ~-5.013), beam 1's token 6
        # (acc ~-5.031 -- its distribution is split with the EOS spike)
        np.testing.assert_array_equal(tokens[:, -1], [5, 7, 6])

    def test_eos_within_rank_gate_finalized(self):
        mlx = small_decoder(3)
        tokens = np.tile(SMALL_PROMPT, (3, 1)).astype(np.int64)
        lp = np.zeros(3, dtype=np.float32)

        logits0 = step0_logits()
        lp0 = log_softmax_np(logits0[0])
        tokens, _, lp = run_mlx_step(mlx, tokens, logits0, lp)

        # step 1: beam 1's EOS (+12) reaches pool rank 1 -> finalized with
        # the length-normalized score (gen_len = 2)
        logits1 = small_logits(
            [
                {5: 10.0},  # beam 0: acc ~0, rank 0
                {SMALL_EOT: 12.0},  # beam 1: EOS acc ~-5.07, rank 1
                {7: 8.0, SMALL_EOT: -100.0},  # beam 2: acc ~-7.07, rank 2
            ]
        )
        tokens, done, lp = run_mlx_step(mlx, tokens, logits1, lp)

        assert len(mlx.finished_sequences[0]) == 1
        ((seq, norm, raw),) = mlx.finished_sequences[0]
        assert seq[-1] == SMALL_EOT
        # raw = beam 1's step-0 accumulated (beam 0's logprob of token 0)
        #      + beam 1's EOS logprob at step 1
        lp1 = log_softmax_np(logits1[1])
        expected_raw = float(lp0[0] + lp1[SMALL_EOT])
        np.testing.assert_allclose(raw, expected_raw, rtol=0, atol=1e-4)
        np.testing.assert_allclose(norm, expected_raw / 2.0, rtol=0, atol=1e-4)
        assert not done


class TestLengthNormalization:
    """Finalized score = accumulated / gen_len ** length_penalty (1.0)."""

    def test_norm_uses_generated_length(self):
        mlx = small_decoder(2)
        tokens = np.tile(SMALL_PROMPT, (2, 1)).astype(np.int64)
        lp = np.zeros(2, dtype=np.float32)

        logits0 = small_logits([{4: 5.0, 0: 0.0}] * 2)
        lp0 = log_softmax_np(logits0[0])
        tokens, _, lp = run_mlx_step(mlx, tokens, logits0, lp)

        logits1 = small_logits([{5: 10.0}] * 2)
        lp1 = log_softmax_np(logits1[0])
        tokens, _, lp = run_mlx_step(mlx, tokens, logits1, lp)

        # step 2: beam 0 proposes EOS; gen_len at acceptance = 3
        logits2 = small_logits([{SMALL_EOT: 10.0}, {6: 10.0}])
        lp2 = log_softmax_np(logits2[0])
        tokens, _done, lp = run_mlx_step(mlx, tokens, logits2, lp)

        assert len(mlx.finished_sequences[0]) == 1
        ((_seq, norm, raw),) = mlx.finished_sequences[0]
        expected_raw = float(lp0[4] + lp1[5] + lp2[SMALL_EOT])
        np.testing.assert_allclose(raw, expected_raw, rtol=0, atol=1e-4)
        np.testing.assert_allclose(norm, expected_raw / 3.0, rtol=0, atol=1e-4)


class TestEarlyStopHeuristic:
    """The flag closes when the finalized set is full AND the best running
    beam, normalized as if it finished now, can no longer beat the worst
    finalized score (TF early_stopping=False)."""

    def test_flag_cannot_close_with_free_slots(self):
        mlx = small_decoder(3)
        tokens = np.tile(SMALL_PROMPT, (3, 1)).astype(np.int64)
        lp = np.zeros(3, dtype=np.float32)

        tokens, _, lp = run_mlx_step(mlx, tokens, step0_logits(), lp)

        # step 1: one weak EOS finalized (beam 1, rank 1) -- two slots free
        logits1 = small_logits(
            [
                {5: 10.0},
                {SMALL_EOT: 10.0},
                {7: 10.0},
            ]
        )
        tokens, done, lp = run_mlx_step(mlx, tokens, logits1, lp)

        assert len(mlx.finished_sequences[0]) == 1
        assert mlx.heuristic_unsatisfied[0], "flag cannot close with free slots"
        assert not done

    def test_full_set_stays_open_while_improvement_possible(self):
        """Fill the set across steps with weaker EOS candidates.

        With early_stopping=False the search keeps running even with a full
        finalized set, as long as the best running beam could still beat the
        worst finalized score. (The set cannot fill in a single step and stay
        open: EOS candidates occupying pool ranks 0..num_beams-1 always score
        above every running beam, closing the heuristic that same step.)
        """
        mlx = small_decoder(3)
        tokens = np.tile(SMALL_PROMPT, (3, 1)).astype(np.int64)
        lp = np.zeros(3, dtype=np.float32)

        # step 0: running = beam 0's tokens 4, 0, 1 (accs ~-0.01, -5.01, -5.01)
        tokens, _, lp = run_mlx_step(mlx, tokens, step0_logits(), lp)

        # step 1: beam 0 stays strong (token 5, acc ~-0.01); beams 1 and 2
        # propose EOS at pool ranks 1-2 (accs ~-5.3) but keep a second-best
        # continuation alive at ~-6.3
        logits1 = small_logits(
            [
                {5: 10.0},
                {SMALL_EOT: 10.0, 6: 9.0},
                {SMALL_EOT: 10.0, 7: 9.0},
            ]
        )
        tokens, done, lp = run_mlx_step(mlx, tokens, logits1, lp)
        assert len(mlx.finished_sequences[0]) == 2
        assert mlx.heuristic_unsatisfied[0]
        assert not done

        # step 2: the weak running beams propose EOS at ranks 1-2 -> the set
        # fills (norms ~-2.11), but the worst slot still holds a step-1 EOS
        # (~-2.66) that the strong beam can beat
        logits2 = small_logits(
            [
                {6: 10.0},
                {SMALL_EOT: 10.0},
                {SMALL_EOT: 10.0},
            ]
        )
        tokens, done, lp = run_mlx_step(mlx, tokens, logits2, lp)

        assert len(mlx.finished_sequences[0]) == 3, "finalized set should be full"
        worst = mlx.finished_sequences[0][-1][1]
        assert -3.0 < worst < -2.0, "worst slot should hold a step-1 EOS (~-2.66)"
        assert mlx.heuristic_unsatisfied[0], (
            "full set, but the strong running beam can still improve on it"
        )
        assert not done

        # step 3: nothing changes -- still open, still not done
        set_after_2 = [seq for seq, _, _ in mlx.finished_sequences[0]]
        logits3 = small_logits([{7: 10.0}, {5: 10.0}, {5: 10.0}])
        tokens, done, lp = run_mlx_step(mlx, tokens, logits3, lp)
        assert mlx.heuristic_unsatisfied[0]
        assert not done
        assert [seq for seq, _, _ in mlx.finished_sequences[0]] == set_after_2

        # step 4: the strong beam proposes EOS (rank 0, norm ~-0.003) ->
        # replaces the worst slot; the surviving weak beams can no longer
        # beat the new worst score -> the flag closes and the search stops
        logits4 = small_logits([{SMALL_EOT: 10.0}, {}, {}])
        tokens, done, lp = run_mlx_step(mlx, tokens, logits4, lp)

        assert not mlx.heuristic_unsatisfied[0], "flag should close"
        assert done
        worst = mlx.finished_sequences[0][-1][1]
        assert -2.2 < worst < -2.0, "worst slot should now hold a step-2 EOS (~-2.11)"
        # the new best finalized sequence is the strong beam's EOS
        assert mlx.finished_sequences[0][0][0][-1] == SMALL_EOT
        assert len(mlx.finished_sequences[0][0][0]) == len(SMALL_PROMPT) + 5


class TestOptionValidation:
    """`beam_scorer` plumbing in DecodingOptions / DecodingTask."""

    def test_invalid_scorer_rejected(self):
        with pytest.raises(ValueError, match="beam_scorer must be"):
            DecodingTask._verify_options(
                None, DecodingOptions(beam_size=3, beam_scorer="gibberish")
            )

    def test_tf_scorer_requires_beam_size(self):
        with pytest.raises(ValueError, match="requires beam_size"):
            DecodingTask._verify_options(None, DecodingOptions(beam_scorer="tf"))

    def test_tf_scorer_rejects_patience(self):
        with pytest.raises(ValueError, match="patience"):
            DecodingTask._verify_options(
                None, DecodingOptions(beam_size=3, patience=2.0, beam_scorer="tf")
            )

    def test_valid_combinations_pass(self):
        DecodingTask._verify_options(None, DecodingOptions())
        DecodingTask._verify_options(None, DecodingOptions(beam_size=3))
        DecodingTask._verify_options(
            None, DecodingOptions(beam_size=3, beam_scorer="tf")
        )
        DecodingTask._verify_options(None, DecodingOptions(beam_size=3, patience=2.0))


class TestWiring:
    """Each scorer gets its ranker: the TF decoder returns candidates already sorted by
    normalized score, the openai one leaves ranking to ``MaximumLikelihoodRanker``."""

    @pytest.mark.parametrize(
        "scorer, decoder_cls, ranker_cls",
        [
            ("openai", BeamSearchDecoder, MaximumLikelihoodRanker),
            ("tf", TFBeamSearchDecoder, PresortedRanker),
        ],
    )
    def test_scorer_builds_its_decoder_and_ranker(
        self, tiny_model, scorer, decoder_cls, ranker_cls
    ):
        options = DecodingOptions(
            language="en", beam_size=3, beam_scorer=scorer, fp16=False
        )
        task = DecodingTask(tiny_model, options)
        assert isinstance(task.decoder, decoder_cls)
        assert isinstance(task.sequence_ranker, ranker_cls)


class TestMaxLengthCandidatesEndToEnd:
    """A candidate finalized at ``max_length`` carries no EOT (as in transformers);
    ``DecodingTask.run`` must keep it whole instead of failing on ``list.index``."""

    def test_run_survives_max_length_hit(self, tiny_model, audio_features):
        # n_text_ctx is 64: a 31-token prompt (the n_ctx // 2 - 1 cap) plus the
        # SOT sequence leaves too few positions for sample_len steps, so every
        # beam reaches max_length before it can emit EOT.
        n_ctx = tiny_model.dims.n_text_ctx
        options = DecodingOptions(
            language="en",
            beam_size=3,
            beam_scorer="tf",
            fp16=False,
            without_timestamps=True,
            prompt=list(range(220, 220 + n_ctx // 2)),
        )
        task = DecodingTask(tiny_model, options)
        result = task.run(audio_features[:1])[0]

        assert result.tokens, "max-length candidate decoded to nothing"
        assert EOT not in result.tokens
        assert task.sample_begin + len(result.tokens) == n_ctx
        assert np.isfinite(result.avg_logprob)
