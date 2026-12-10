"""Decoding on top of upstream ``mlx_whisper.decoding``.

mlx-whisper (pinned in pyproject.toml) provides everything that is unchanged:
the greedy decoder, the rankers, the suppress filters, language detection and
the decode loop. This module adds only what mlx-beamwhisper changes:

- ``BeamSearchDecoder`` (openai-whisper semantics, with patience) and
  ``TFBeamSearchDecoder`` (transformers' ``_beam_search``) -- upstream raises
  NotImplementedError for ``beam_size``.
- ``DecodingOptions``: ``beam_scorer`` and ``suppress_blank_after_timestamp``.
- ``Inference.rearrange_kv_cache``: gathers only the self-attention KV cache.
- ``ApplyTimestampRules.apply``: the timestamp-pair rules of openai-whisper and
  transformers (upstream masks one timestamp too few and decides
  timestamp-vs-text on the unmasked distribution).
- ``SuppressBlankAfterTimestamp`` (chunked long-form).
- ``DecodingTask``: wires the above in, and repeats the audio features per beam.

Names that upstream provides unchanged are re-exported, so
``mlx_beamwhisper.decoding`` stays a complete decoding module.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_whisper import decoding as _upstream
from mlx_whisper.audio import CHUNK_LENGTH
from mlx_whisper.decoding import (  # noqa: F401  (re-exported, unchanged upstream)
    DecodingResult,
    GreedyDecoder,
    LogitFilter,
    MaximumLikelihoodRanker,
    SequenceRanker,
    SuppressBlank,
    SuppressTokens,
    TokenDecoder,
    categorical,
    compression_ratio,
    detect_language,
)
from mlx_whisper.tokenizer import Tokenizer, get_tokenizer


if TYPE_CHECKING:
    from .whisper import Whisper


@dataclass(frozen=True)
class DecodingOptions(_upstream.DecodingOptions):
    """Upstream's options plus the two mlx-beamwhisper knobs below."""

    # which beam-search implementation to run when beam_size is set:
    # "openai" (default) = the classic decoder (per-beam top-(beam_size+1)
    # candidate pool, patience stop rule); "tf" = transformers' refactored
    # `_beam_search` as ported in TFBeamSearchDecoder (global top-
    # 2*beam_size pool, early-stop heuristic). Applies when beam_size is set.
    beam_scorer: str = "openai"

    # also suppress a bare space as the first text token after the opening timestamp; without
    # it a window starting mid-speech can collapse to "<|0.00|> ' ' <|t|>" (an empty segment)
    suppress_blank_after_timestamp: bool = False


class Inference(_upstream.Inference):
    """The decoder forward pass with a KV cache laid out for decoding.

    It computes what upstream's ``TextDecoder.__call__`` computes, bit for bit
    (``tests/test_fast_inference.py``), with less work and memory:

    - Cross-attention K/V is projected once per *audio*, not once per beam, and
      broadcast over the ``n_group`` beams (or best-of samples) of that audio in
      the attention matmuls. The projection is row-independent and a broadcast
      batch dimension feeds the same kernel the same values, so the result is
      unchanged; the cross-KV memory shrinks ``n_group``-fold (~1 GB at beam 5 on
      large models, ~4 GB with chunked mode's batch of 4).
    - The cross K is stored already scaled and transposed, exactly as upstream's
      ``qkv_attention`` builds it, instead of being rescaled from the cached
      projection on every step and layer (a full pass over the cross K per
      step).
    - The self-attention K is cached pre-scaled for the same reason.

    ``kv_cache`` holds one ``(k_scaled, v)`` pair of shape
    ``(n_batch, length, n_state)`` per layer; ``cross_kv`` one
    ``(k, v)`` pair of per-head views of shape ``(n_audio, n_head, ...)``.
    ``model.decoder``'s parameters are used as they are.
    """

    # Dispatch the graph to the GPU every this many layers while the rest is
    # still being built (0: only at the end). The beam decoders wait for each
    # step's logits, so otherwise the GPU idles while Python builds the next
    # step's graph. The same operations run either way. Every 8 layers was
    # ~4% faster than 0 on nb-whisper-large (beam 5) for ~50 MB more peak.
    async_eval_every = 8

    def __init__(self, model: "Whisper", n_group: int = 1):
        super().__init__(model)
        self.n_group = n_group
        self.cross_kv = None

    def reset(self):
        self.kv_cache = None
        self.cross_kv = None

    def _project_cross_kv(self, audio_features: mx.array):
        n_audio, n_frames, _ = audio_features.shape
        cross_kv = []
        for block in self.model.decoder.blocks:
            attn = block.cross_attn
            n_head = attn.n_head
            scale = (audio_features.shape[-1] // n_head) ** -0.25
            k = attn.key(audio_features)
            v = attn.value(audio_features)
            # The same expressions as upstream's qkv_attention, so the arrays
            # have the same values and the same memory layout.
            k = k.reshape(n_audio, n_frames, n_head, -1).transpose(0, 2, 3, 1) * scale
            v = v.reshape(n_audio, n_frames, n_head, -1).transpose(0, 2, 1, 3)
            cross_kv.append((k, v))
        return cross_kv

    def forward(self, tokens: mx.array, audio_features: mx.array) -> mx.array:
        """Decoder logits for ``tokens``, in the model's dtype, shape
        ``(n_batch, n_tokens, n_vocab)``.

        ``audio_features`` holds one row per audio (``n_batch // n_group``),
        not one per beam.
        """
        decoder = self.model.decoder
        if self.cross_kv is None:
            self.cross_kv = self._project_cross_kv(audio_features)
        n_batch, n_ctx = tokens.shape
        n_audio = n_batch // self.n_group
        offset = self.kv_cache[0][0].shape[1] if self.kv_cache else 0
        x = (
            decoder.token_embedding(tokens)
            + decoder.positional_embedding[offset : offset + n_ctx]
        )
        mask = decoder._mask[:n_ctx, :n_ctx]

        new_cache = []
        for e, block in enumerate(decoder.blocks):
            # self-attention (upstream MultiHeadAttention with xa=None)
            attn = block.attn
            n_head = attn.n_head
            n_state = x.shape[-1]
            scale = (n_state // n_head) ** -0.25
            h = block.attn_ln(x)
            q = attn.query(h)
            k = attn.key(h) * scale
            v = attn.value(h)
            if self.kv_cache is not None:
                k_cache, v_cache = self.kv_cache[e]
                k = mx.concatenate([k_cache, k], axis=1)
                v = mx.concatenate([v_cache, v], axis=1)
            new_cache.append((k, v))
            n_kv = k.shape[1]
            qh = q.reshape(n_batch, n_ctx, n_head, -1).transpose(0, 2, 1, 3) * scale
            kh = k.reshape(n_batch, n_kv, n_head, -1).transpose(0, 2, 3, 1)
            vh = v.reshape(n_batch, n_kv, n_head, -1).transpose(0, 2, 1, 3)
            qk = qh @ kh
            qk = qk + mask
            w = mx.softmax(qk, axis=-1, precise=True)
            out = (w @ vh).transpose(0, 2, 1, 3).reshape(n_batch, n_ctx, n_state)
            x += attn.out(out)

            # cross-attention against this audio's K/V, shared by its beams
            cattn = block.cross_attn
            ck, cv = self.cross_kv[e]
            q = cattn.query(block.cross_attn_ln(x))
            if self.n_group == 1:
                qh = q.reshape(n_batch, n_ctx, n_head, -1).transpose(0, 2, 1, 3) * scale
                w = mx.softmax(qh @ ck, axis=-1, precise=True)
                out = (w @ cv).transpose(0, 2, 1, 3)
            else:
                g = self.n_group
                qh = (
                    q.reshape(n_audio, g, n_ctx, n_head, -1).transpose(0, 1, 3, 2, 4)
                    * scale
                )
                w = mx.softmax(qh @ ck[:, None], axis=-1, precise=True)
                out = (w @ cv[:, None]).transpose(0, 1, 3, 2, 4)
            x += cattn.out(out.reshape(n_batch, n_ctx, n_state))

            x = x + block.mlp2(nn.gelu(block.mlp1(block.mlp_ln(x))))
            if self.async_eval_every and (e + 1) % self.async_eval_every == 0:
                mx.async_eval(x)

        self.kv_cache = new_cache
        x = decoder.ln(x)
        return decoder.token_embedding.as_linear(x)

    def logits(self, tokens: mx.array, audio_features: mx.array) -> mx.array:
        return self.forward(tokens, audio_features).astype(mx.float32)

    def rearrange_kv_cache(self, source_indices):
        """Gather the self-attention KV cache at ``source_indices`` after the
        beams reorder.

        Cross-attention K/V is per audio and a beam only ever takes over a
        beam of the same audio, so it needs no gather.
        """
        if source_indices != list(range(len(source_indices))):
            assert self.kv_cache is not None, "forward() fills the cache first"
            index = mx.array(source_indices)
            self.kv_cache = [(k[index], v[index]) for k, v in self.kv_cache]


class PresortedRanker(SequenceRanker):
    """Select candidate 0, the best-scoring candidate.

    ``TFBeamSearchDecoder.finalize`` returns candidates pre-sorted by their
    normalized finalized score (accumulated / gen_len ** length_penalty), so
    slot 0 is the winner. Use ``MaximumLikelihoodRanker`` instead for
    decoders that return raw accumulated log-probs (``BeamSearchDecoder``,
    ``GreedyDecoder``).
    """

    def rank(self, tokens, sum_logprobs):  # noqa: ARG002  (SequenceRanker's signature)
        return [0 for _ in tokens]


class TopCandidates:
    """Each row's highest log-probabilities, found on the GPU, with an exactness flag.

    The beam decoders select candidates the way openai-whisper does, with
    ``np.argpartition`` over the full vocabulary of every beam (about 0.35 ms
    per row on the CPU). Which of several *tied* values ``argpartition`` keeps,
    and the order ``argsort`` then leaves them in, depends on numpy internals,
    and float16 logits tie often. So a row's GPU top-``m`` is used only when
    its ``m`` values are strictly decreasing and the row has no NaN: then the
    top ``m - 1`` set and its order are unique, and any correct selection
    finds them. Other rows (``exact[row]`` False) are redone with the original
    numpy code on ``full_row(row)``.
    """

    def __init__(self, logits: mx.array, sum_logprobs: mx.array, m: int):
        n_vocab = logits.shape[-1]
        # the same log-softmax as before, so the values are the same
        self.logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        top = mx.argpartition(self.logprobs, kth=n_vocab - m, axis=-1)[:, n_vocab - m :]
        values = mx.take_along_axis(self.logprobs, top, axis=-1)
        has_nan = mx.isnan(self.logprobs).any(axis=-1)
        mx.eval(self.logprobs, top, values, has_nan, sum_logprobs)
        top, values = np.array(top), np.array(values)
        order = np.argsort(-values, axis=-1, kind="stable")
        self.indices = np.take_along_axis(top, order, axis=-1)  # value descending
        self.values = np.take_along_axis(values, order, axis=-1)
        self.has_nan = np.array(has_nan)
        self.exact = ~self.has_nan & np.all(
            self.values[:, :-1] > self.values[:, 1:], axis=-1
        )
        self.sum_logprobs = np.array(sum_logprobs)

    def full_row(self, row: int) -> np.ndarray:
        return np.array(self.logprobs[row])


class BeamSearchDecoder(TokenDecoder):
    """Beam search decoder using dict-keyed sequence tracking.

    Mirrors OpenAI's original torch BeamSearchDecoder almost line-for-line.
    Each candidate sequence is stored as a full tuple of token ids in a dict,
    which simultaneously deduplicates, scores, and tracks history.

    Args:
        beam_size: Number of beams to maintain during search.
        eot: End-of-text token id.
        inference: Inference object with ``rearrange_kv_cache`` method.
        patience: Multiplier for how many finished candidates to accumulate
            before stopping. ``None`` defaults to 1.0.
    """

    def __init__(
        self,
        beam_size: int,
        eot: int,
        inference,
        patience: float | None = None,
    ):
        self.beam_size = beam_size
        self.eot = eot
        self.inference = inference
        self.patience = patience or 1.0
        self.max_candidates: int = round(beam_size * self.patience)
        # per audio; empty until the first update (or finalize) sets it up
        self.finished_sequences: list[dict[tuple[int, ...], float]] = []

        assert self.max_candidates > 0, (
            f"Invalid beam size ({beam_size}) or patience ({patience})"
        )

    def reset(self):
        """Reset state for a new decoding run."""
        self.finished_sequences = []

    def lookahead_matters(self) -> bool:
        """Whether another ``update`` after completion could change the result.

        It can't: completion means every audio holds ``max_candidates``
        finished sequences, and the merge adds none past that.
        """
        return False

    def _validate_input_shape(self, tokens: mx.array):
        """Validate that the input tokens shape is compatible with beam size."""
        if tokens.shape[0] % self.beam_size != 0:
            raise ValueError(f"{tokens.shape}[0] % {self.beam_size} != 0")

    def _initialize_state_if_needed(self, n_audio: int):
        """Initialize finished sequences state if not already done."""
        if not self.finished_sequences:
            self.finished_sequences = [{} for _ in range(n_audio)]

    def _score_candidates_for_audio(
        self, i: int, tokens_list: list, top: TopCandidates
    ) -> tuple[dict, dict]:
        """Score candidates for a single audio sample.

        Returns:
            tuple of (scores, sources) dictionaries
        """
        scores: dict[tuple[int, ...], float] = {}
        sources: dict[tuple[int, ...], int] = {}
        top_k = self.beam_size + 1

        # Score all candidates: each beam proposes its top-(beam_size+1).
        for j in range(self.beam_size):
            idx = i * self.beam_size + j
            prefix = tokens_list[idx]
            if top.exact[idx]:
                top_indices = top.indices[idx, :top_k].tolist()
                top_values = top.values[idx, :top_k]
            else:
                # ties or NaN in this row: the original numpy selection
                row = top.full_row(idx)
                top_indices = np.argpartition(row, -top_k)[-top_k:]
                top_indices = top_indices[np.argsort(-row[top_indices])]
                top_values = row[top_indices]
                top_indices = top_indices.tolist()

            for token, logprob in zip(top_indices, top_values, strict=True):
                # float32 + float32, as before
                new_logprob = float(top.sum_logprobs[idx] + logprob)
                sequence = (*prefix, token)
                scores[sequence] = new_logprob
                sources[sequence] = idx

        return scores, sources

    def _select_top_beams_and_finished(
        self, scores: dict, sources: dict
    ) -> tuple[list, list, dict]:
        """Select top beams and separate finished (EOT) sequences.

        Returns:
            tuple of (next_tokens, source_indices, finished) lists/dict
        """
        next_tokens: list[list[int]] = []
        source_indices: list[int] = []
        finished: dict[tuple[int, ...], float] = {}

        # Pick the top beam_size non-EOT sequences; collect EOT sequences.
        saved = 0
        for sequence in sorted(scores, key=scores.__getitem__, reverse=True):
            if sequence[-1] == self.eot:
                finished[sequence] = scores[sequence]
            else:
                next_tokens.append(list(sequence))
                source_indices.append(sources[sequence])
                saved += 1
                if saved == self.beam_size:
                    break

        return next_tokens, source_indices, finished

    def _update_kv_cache(self, source_indices: list[int]):
        """Update the KV cache based on selected source indices."""
        self.inference.rearrange_kv_cache(source_indices)

    def _merge_finished_sequences(
        self, finished_sequences: list[dict[tuple[int, ...], float]]
    ) -> bool:
        """Merge newly finished sequences and check if decoding is complete.

        Returns:
            bool indicating if all audio samples have enough candidates
        """
        # Merge newly finished sequences into the persistent store.
        assert len(self.finished_sequences) == len(finished_sequences)
        for previously_finished, newly_finished in zip(
            self.finished_sequences, finished_sequences, strict=True
        ):
            for seq in sorted(
                newly_finished, key=newly_finished.__getitem__, reverse=True
            ):
                if len(previously_finished) >= self.max_candidates:
                    break
                previously_finished[seq] = newly_finished[seq]

        return all(len(seqs) >= self.max_candidates for seqs in self.finished_sequences)

    def update(
        self,
        tokens: mx.array,
        logits: mx.array,
        sum_logprobs: mx.array,
    ) -> tuple[mx.array, bool, mx.array]:
        """Select next tokens via beam search.

        Args:
            tokens: All tokens so far, shape ``(n_batch, seq_len)``.
            logits: Decoder output logits, shape ``(n_batch, vocab_size)``.
            sum_logprobs: Cumulative log-probs per beam, shape ``(n_batch,)``.

        Returns:
            A 3-tuple ``(tokens, completed, sum_logprobs)``.
        """
        self._validate_input_shape(tokens)

        n_audio = tokens.shape[0] // self.beam_size
        self._initialize_state_if_needed(n_audio)

        top = TopCandidates(logits, sum_logprobs, self.beam_size + 2)
        tokens_list = np.array(tokens).tolist()

        next_tokens: list[list[int]] = []
        source_indices: list[int] = []
        finished_sequences: list[dict[tuple[int, ...], float]] = []
        new_sum_logprobs: list[float] = []

        for i in range(n_audio):
            scores, sources = self._score_candidates_for_audio(i, tokens_list, top)

            beam_next_tokens, beam_source_indices, finished = (
                self._select_top_beams_and_finished(scores, sources)
            )

            next_tokens.extend(beam_next_tokens)
            source_indices.extend(beam_source_indices)
            # Convert beam_next_tokens to tuples to look up scores
            new_sum_logprobs.extend([scores[tuple(seq)] for seq in beam_next_tokens])
            finished_sequences.append(finished)

        tokens = mx.array(next_tokens)
        sum_logprobs = mx.array(new_sum_logprobs)
        self._update_kv_cache(source_indices)

        completed = self._merge_finished_sequences(finished_sequences)
        return tokens, completed, sum_logprobs

    def drain_unfinished_beams(
        self, n_audio: int, sum_logprobs_np: np.ndarray, tokens_np: np.ndarray
    ):
        """Drain unfinished beams into finished sequences, sorted by score descending."""
        for i in range(n_audio):
            if len(self.finished_sequences[i]) < self.beam_size:
                for j in list(np.argsort(sum_logprobs_np[i]))[::-1]:
                    sequence = (*tokens_np[i, j].tolist(), self.eot)
                    self.finished_sequences[i][sequence] = float(sum_logprobs_np[i][j])
                    if len(self.finished_sequences[i]) >= self.beam_size:
                        break

    def _build_sequence_output(
        self, n_audio: int, tokens_np: np.ndarray
    ) -> tuple[list[list[list[int]]], list[list[float]]]:
        """Build padded sequence output from finished sequences.

        Returns:
            tuple of (all_seqs, all_scores) where:
            - all_seqs: list of sequences per audio sample
            - all_scores: list of scores per audio sample
        """
        all_seqs: list[list[list[int]]] = []
        all_scores: list[list[float]] = []

        for i in range(n_audio):
            seqs = [list(s) for s in self.finished_sequences[i]]
            scores = list(self.finished_sequences[i].values())

            if not seqs:
                seqs = [[*tokens_np[i, 0], self.eot]]
                scores = [float("-inf")]

            max_len = max(len(s) for s in seqs)
            seqs = [s + [self.eot] * (max_len - len(s)) for s in seqs]
            all_seqs.append(seqs)
            all_scores.append(scores)

        return all_seqs, all_scores

    def _pad_sequences_to_global_max(
        self, all_seqs: list[list[list[int]]]
    ) -> list[list[list[int]]]:
        """Pad all sequences to the global maximum length across all audio samples."""
        global_max_len = max(len(s) for seqs in all_seqs for s in seqs)
        return [
            [s + [self.eot] * (global_max_len - len(s)) for s in seqs]
            for seqs in all_seqs
        ]

    def finalize(  # pyright: ignore[reportIncompatibleMethodOverride]  (upstream's annotation; it returns arrays too)
        self,
        tokens: mx.array,
        sum_logprobs: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Finalize beam search and return padded candidate sequences.

        Args:
            tokens: Shape ``(n_audio, n_group, seq_len)``.
            sum_logprobs: Shape ``(n_audio, n_group)``.

        Returns:
            A 2-tuple ``(tokens, sum_logprobs)`` as padded ``mx.array``s.
        """
        n_audio = tokens.shape[0]
        mx.eval(tokens, sum_logprobs)
        sum_logprobs_np = np.array(sum_logprobs)
        tokens_np = np.array(tokens)

        if not self.finished_sequences:
            self.finished_sequences = [{} for _ in range(n_audio)]

        self.drain_unfinished_beams(n_audio, sum_logprobs_np, tokens_np)

        all_seqs, all_scores = self._build_sequence_output(n_audio, tokens_np)

        padded_seqs = self._pad_sequences_to_global_max(all_seqs)

        return mx.array(padded_seqs), mx.array(all_scores)


class TFBeamSearchDecoder(TokenDecoder):
    """Beam search mirroring transformers' refactored ``_beam_search``.

    Ported from transformers 5.12.1. Where it differs from the OpenAI
    decoder above:

    1. Candidate pool: the global top ``max(2, 1 + n_eos) * num_beams``
       accumulated log-probs over the flattened ``num_beams x vocab``
       matrix (10 candidates at beam 5); the OpenAI decoder takes each
       beam's own top ``num_beams + 1`` (30 at beam 5).
    2. EOS finalization: an EOS candidate enters the finished set only if
       it ranks within the top ``num_beams`` of the pool, and its score is
       length-normalized at acceptance (``accumulated / gen_len **
       length_penalty``); the OpenAI decoder finalizes every EOS candidate
       and normalizes later in the ranker. Hence ``PresortedRanker`` here.
    3. Stopping: TF's early-stop heuristic -- all ``num_beams`` finalized
       AND the best running beam, normalized as if it finished now, no
       longer beats the worst finalized score -- or ``max_length``. The
       OpenAI decoder instead stops after ``beam_size * patience`` finished
       candidates, a rule with no TF equivalent, so ``patience`` is
       rejected for this scorer in ``_verify_options``.
    4. Running beams: the top ``num_beams`` of the pool with finished
       candidates masked to -1e9. The pool is twice the beam count and each
       beam proposes EOS at most once, so ``num_beams`` non-finished
       candidates always exist; when every candidate hits ``max_length``
       the search stops that same step.

    Settings pinned to nb-whisper-large's ``generation_config.json``:
    a single EOS token, ``length_penalty`` 1.0, ``early_stopping`` False,
    ``max_length`` 448 (= the model's text context).
    """

    def __init__(
        self,
        beam_size: int,
        eot: int,
        inference,
        sample_begin: int,
        *,
        length_penalty: float = 1.0,
        max_length: int = 448,
    ):
        self.beam_size = beam_size
        self.eot = eot
        self.inference = inference
        self.sample_begin = sample_begin  # TF's decoder_prompt_len
        self.length_penalty = length_penalty
        self.max_length = max_length
        # Single eos_token_id in this model's generation config, so the pool
        # is max(2, 1 + 1) * num_beams = 2 * num_beams candidates.
        self.beams_to_keep = max(2, 1 + 1) * beam_size
        # Per audio: list of (sequence, normalized_score, raw_accumulated),
        # kept sorted by normalized score (slot 0 = best) and capped at
        # beam_size -- the finalized-set slots of `_update_finished_beams`.
        # Empty until the first update sets them up.
        self.finished_sequences: list[list[tuple[tuple[int, ...], float, float]]] = []
        # Per audio: `_check_early_stop_heuristic`'s
        # is_early_stop_heuristic_unsatisfied (monotonically decreasing).
        self.heuristic_unsatisfied: list[bool] = []

    def reset(self):
        """Reset state for a new decoding run."""
        self.finished_sequences = []
        self.heuristic_unsatisfied = []

    def lookahead_matters(self) -> bool:
        """Whether another ``update`` after completion could change the result.

        An audio whose early-stop heuristic is still open (it completed because
        every candidate hit ``max_length``) would still take finalized
        candidates from it.
        """
        return any(self.heuristic_unsatisfied)

    def _validate_input_shape(self, tokens: mx.array):
        """Validate that the input tokens shape is compatible with beam size."""
        if tokens.shape[0] % self.beam_size != 0:
            raise ValueError(f"{tokens.shape}[0] % {self.beam_size} != 0")

    def _candidate_pool(
        self, i: int, tokens_list: list, top: TopCandidates, sum_logprobs_np: np.ndarray
    ) -> list[tuple[tuple[int, ...], float, int, int]]:
        """Global top-K accumulated log-probs over the flattened
        ``beam_size x vocab`` matrix (TF ``_get_top_k_continuations``).

        K candidates per beam suffice: the global top-K can take at most K
        from any single beam. Ties break on the lower flat index, matching
        ``torch.topk``. Candidates are keyed by (beam of origin, token), not
        by token sequence alone: TF's flattened pool keeps step-0 clones
        distinct even when they extend the same prefix, and keying by
        sequence could shrink the pool below ``num_beams`` when the logit
        filters leave few finite log-probs.

        The pool comes from each beam's top K + 1 (``top``). It is the same
        pool a selection over the whole matrix gives when the K-th and
        (K+1)-th accumulated scores differ (and no beam has NaN): the K best
        are then unique, and ties among them break on the flat index either
        way. Otherwise the whole matrix is searched, as before.

        Returns a list of ``(sequence, accumulated_logprob, source_batch_index,
        pool_rank)`` sorted by accumulated logprob descending.
        """
        bs = self.beam_size
        start = i * bs
        vocab_size = top.logprobs.shape[-1]
        k = min(self.beams_to_keep, bs * vocab_size)

        picked = None
        if not top.has_nan[start : start + bs].any():
            rows = np.arange(bs)[:, None]
            # float32 + float32 per candidate, as in the full matrix
            acc = (
                sum_logprobs_np[start : start + bs, None]
                + top.values[start : start + bs]
            ).reshape(-1)
            flat = (rows * vocab_size + top.indices[start : start + bs]).reshape(-1)
            order = np.lexsort((flat, -acc))
            if acc[order[k - 1]] > acc[order[k]]:
                picked = flat[order[:k]], acc[order[:k]]
        if picked is None:
            logprobs_np = np.array(top.logprobs[start : start + bs])
            acc = sum_logprobs_np[start : start + bs, None] + logprobs_np
            flat = acc.reshape(-1)
            sel = np.argpartition(flat, -k)[-k:]
            # score descending, then flat index ascending (torch.topk tie order)
            flat_idx = sel[np.lexsort((sel, -flat[sel]))]
            picked = flat_idx, flat[flat_idx]
        flat_idx, scores = picked

        return [
            (
                (*tokens_list[start + int(f // vocab_size)], int(f % vocab_size)),
                float(score),
                start + int(f // vocab_size),
                rank,
            )
            for rank, (f, score) in enumerate(
                zip(flat_idx.tolist(), scores, strict=True)
            )
        ]

    def update(
        self,
        tokens: mx.array,
        logits: mx.array,
        sum_logprobs: mx.array,
    ) -> tuple[mx.array, bool, mx.array]:
        """Select next tokens via the TF beam-search semantics."""
        self._validate_input_shape(tokens)

        n_audio = tokens.shape[0] // self.beam_size
        first_step = not self.finished_sequences
        if first_step:
            self.finished_sequences = [[] for _ in range(n_audio)]
            self.heuristic_unsatisfied = [True] * n_audio

        top = TopCandidates(logits, sum_logprobs, self.beams_to_keep + 1)
        sum_logprobs_np = top.sum_logprobs
        tokens_list = np.array(tokens).tolist()

        if first_step:
            # The main loop starts every beam at 0, but every beam holds the
            # same prefix on the first step, so TF inits beam 0 to 0 and the
            # rest to -1e9 ("only tokens of the first beam are considered").
            # Mirror that exactly so the step-0 pool is beam 0's top
            # candidates regardless of the accumulated scores passed in.
            sum_logprobs_np = sum_logprobs_np.copy()
            for i in range(n_audio):
                start = i * self.beam_size
                sum_logprobs_np[start] = 0.0
                sum_logprobs_np[start + 1 : start + self.beam_size] = -1e9

        # Generated tokens after appending the next one. TF normalizes
        # finalized scores by ``cur_len + 1 - decoder_prompt_len`` and the
        # early-stop heuristic by ``cur_len - decoder_prompt_len`` *after*
        # incrementing ``cur_len`` -- the same number, computed once here.
        gen_len = tokens.shape[1] + 1 - self.sample_begin
        hits_max_length = tokens.shape[1] + 1 >= self.max_length

        next_tokens: list[list[int]] = []
        source_indices: list[int] = []
        new_sum_logprobs: list[float] = []
        completed = True

        for i in range(n_audio):
            pool = self._candidate_pool(i, tokens_list, top, sum_logprobs_np)
            hits = [(seq[-1] == self.eot or hits_max_length) for seq, _, _, _ in pool]

            # Running beams for the next step: top beam_size of the pool
            # with finished candidates masked to -1e9 (TF
            # `_get_running_beams_for_next_iteration`). Stable sorting keeps
            # pool order among ties, matching topk's tie behavior.
            running = sorted(
                (
                    (seq, score + (-1e9 if hit else 0.0), source)
                    for (seq, score, source, _), hit in zip(pool, hits, strict=True)
                ),
                key=lambda item: -item[1],
            )[: self.beam_size]

            for seq, masked, source in running:
                next_tokens.append(list(seq))
                source_indices.append(source)
                new_sum_logprobs.append(masked)

            # Finalized: only candidates that hit a stopping criterion within
            # the top beam_size of the pool enter (TF `_update_finished_beams`
            # + top_num_beam_mask). The ``(~is_early_stop_heuristic_unsatisfied)
            # * -1e9`` mask in TF means an audio whose heuristic has closed
            # adds no new finalized candidates while other audios still run.
            if self.heuristic_unsatisfied[i]:
                finished = self.finished_sequences[i]
                for (seq, score, _, rank), hit in zip(pool, hits, strict=True):
                    if hit and rank < self.beam_size:
                        norm = score / gen_len**self.length_penalty
                        finished.append((seq, norm, score))
                finished.sort(key=lambda item: item[1], reverse=True)
                del finished[self.beam_size :]

            # Early-stop heuristic (TF `_check_early_stop_heuristic`,
            # early_stopping=False): the best running beam, normalized as if
            # it finished right now, must still beat the worst finalized
            # score. TF's worst-finished is a per-slot ``where``: while any
            # slot is unfilled it reads -1e9, so the flag can only close once
            # the finalized set is full.
            best_possible = running[0][1] / gen_len**self.length_penalty
            if len(self.finished_sequences[i]) == self.beam_size:
                worst_finished = self.finished_sequences[i][-1][1]
            else:
                worst_finished = -1e9
            self.heuristic_unsatisfied[i] &= best_possible > worst_finished

            # TF `_beam_search_has_unfinished_sequences` with
            # early_stopping=False: an audio stops when its heuristic has
            # closed or no pool candidate can continue (all hit max_length).
            unfinished = self.heuristic_unsatisfied[i] and not all(hits)
            completed = completed and not unfinished

        tokens = mx.array(next_tokens)
        sum_logprobs = mx.array(new_sum_logprobs)
        self.inference.rearrange_kv_cache(source_indices)

        return tokens, completed, sum_logprobs

    def finalize(  # pyright: ignore[reportIncompatibleMethodOverride]  (upstream's annotation; it returns arrays too)
        self,
        tokens: mx.array,
        sum_logprobs: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Return the finalized candidates, best first.

        Sequences are ordered by their (already normalized) finalized score,
        so ``PresortedRanker`` picks slot 0. The returned ``sum_logprobs``
        are the raw accumulated log-probs, matching ``BeamSearchDecoder``'s
        output and ``DecodingTask.run``'s avg_logprob computation.
        """
        n_audio, _, seq_len = tokens.shape
        mx.eval(tokens, sum_logprobs)
        tokens_np = np.array(tokens)
        sum_logprobs_np = np.array(sum_logprobs)

        if not self.finished_sequences:
            self.finished_sequences = [[] for _ in range(n_audio)]

        for i in range(n_audio):
            if len(self.finished_sequences[i]) < self.beam_size:
                # The main loop can end the search (at the n_ctx // 2 step
                # cap) while finalized slots are still free. Fill the free
                # slots from the running beams: append EOT and normalize by
                # the current generated length. (A max_length hit in the
                # pool is finalized without EOT; DecodingTask.run keeps it whole.)
                gen_len = max(seq_len - self.sample_begin, 1)
                for j in np.argsort(-sum_logprobs_np[i], kind="stable"):
                    if len(self.finished_sequences[i]) >= self.beam_size:
                        break
                    seq = (*tokens_np[i, j].tolist(), self.eot)
                    raw = float(sum_logprobs_np[i, j])
                    self.finished_sequences[i].append(
                        (seq, raw / gen_len**self.length_penalty, raw)
                    )

        all_seqs: list[list[list[int]]] = []
        all_scores: list[list[float]] = []
        for i in range(n_audio):
            finished = sorted(
                self.finished_sequences[i], key=lambda item: item[1], reverse=True
            )
            if not finished:
                # No finalized candidates (e.g. the search never ran): fall
                # back to beam 0 + EOT with score -inf.
                all_seqs.append([[*tokens_np[i, 0], self.eot]])
                all_scores.append([float("-inf")])
            else:
                all_seqs.append([list(seq) for seq, _, _ in finished])
                all_scores.append([raw for _, _, raw in finished])

        global_max_len = max(len(s) for seqs in all_seqs for s in seqs)
        padded_seqs = [
            [s + [self.eot] * (global_max_len - len(s)) for s in seqs]
            for seqs in all_seqs
        ]
        return mx.array(padded_seqs), mx.array(all_scores)


class SuppressBlankAfterTimestamp(LogitFilter):
    """Suppress a bare space as the first token after the opening timestamp.

    Only the space: end-of-text stays allowed, so a genuinely empty window can still end.
    """

    def __init__(self, tokenizer: Tokenizer, sample_begin: int, n_vocab: int):
        self.sample_begin = sample_begin
        mask = np.zeros(n_vocab, np.float32)
        mask[tokenizer.encode(" ")] = -np.inf
        self.mask = mx.array(mask)

    def apply(self, logits: mx.array, tokens: mx.array) -> mx.array:
        if tokens.shape[1] == self.sample_begin + 1:
            return logits + self.mask
        return logits


class ApplyTimestampRules(_upstream.ApplyTimestampRules):
    def masked_ranges(self, tokens: np.ndarray, n_vocab: int) -> tuple[np.ndarray, ...]:
        """Per row, the vocabulary ranges the rules forbid at this step.

        Row ``k`` forbids ``[0, text_end)``, ``[timestamp_begin, ts_end)``,
        ``[late_begin, n_vocab)`` and ``<|notimestamps|>``; this is every rule
        of openai-whisper's ``ApplyTimestampRules`` except the probability-mass
        rule, which ``apply`` adds on the GPU.
        """
        tb = self.tokenizer.timestamp_begin
        eot = self.tokenizer.eot
        n_batch, n_tokens = tokens.shape
        seq = tokens[:, self.sample_begin :]
        n = seq.shape[1]
        is_ts = seq >= tb

        ## timestamps have to appear in pairs, except directly before EOT
        last_was_timestamp = is_ts[:, -1] if n >= 1 else np.zeros(n_batch, bool)
        penultimate_was_timestamp = is_ts[:, -2] if n > 1 else np.ones(n_batch, bool)
        opens_pair = last_was_timestamp & ~penultimate_was_timestamp
        closed_pair = last_was_timestamp & penultimate_was_timestamp
        # after a closed pair: not a timestamp; after an opening one: not text
        text_end = np.where(opens_pair, eot, 0)

        # timestamps can't decrease: mask those below the last one, plus one
        # more so each segment has a nonzero length (not for a closing timestamp)
        has_ts = is_ts.any(axis=1) if n >= 1 else np.zeros(n_batch, bool)
        last_pos = (
            n - 1 - np.argmax(is_ts[:, ::-1], axis=1)
            if n >= 1
            else np.zeros(n_batch, int)
        )
        last_ts = (
            seq[np.arange(n_batch), last_pos] if n >= 1 else np.zeros(n_batch, int)
        )
        ts_end = np.where(has_ts, np.where(opens_pair, last_ts, last_ts + 1), tb)
        ts_end = np.where(closed_pair, n_vocab, ts_end)

        late_begin = np.full(n_batch, n_vocab)
        if n_tokens == self.sample_begin:
            # suppress generating non-timestamp tokens at the beginning
            text_end[:] = tb
            # apply the `max_initial_timestamp` option
            if self.max_initial_timestamp_index is not None:
                late_begin[:] = tb + self.max_initial_timestamp_index + 1
        return text_end, ts_end, late_begin

    def apply(self, logits: mx.array, tokens: mx.array) -> mx.array:
        n_vocab = logits.shape[-1]
        tb = self.tokenizer.timestamp_begin
        text_end, ts_end, late_begin = (
            mx.array(r[:, None]) for r in self.masked_ranges(np.array(tokens), n_vocab)
        )
        col = mx.arange(n_vocab)
        forbidden = (
            (col < text_end) | ((col >= tb) & (col < ts_end)) | (col >= late_begin)
        )
        if self.tokenizer.no_timestamps is not None:
            # suppress <|notimestamps|> which is handled by without_timestamps
            forbidden = forbidden | (col == self.tokenizer.no_timestamps)
        # the same float32 0/-inf mask as building it in numpy
        mask = mx.where(
            forbidden, mx.array(-np.inf, mx.float32), mx.array(0.0, mx.float32)
        )

        # if sum of probability over timestamps is above any other token, sample timestamp
        # Decide timestamp-vs-text on the masked logits, matching
        # openai/whisper and transformers: the pair mask has already zeroed
        # the timestamps of a closed pair, so the decision uses the post-mask
        # distribution.
        masked = logits + mask
        logprobs = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
        timestamp_logprob = logprobs[:, self.tokenizer.timestamp_begin :].logsumexp(
            axis=-1, keepdims=True
        )
        max_text_token_logprob = logprobs[:, : self.tokenizer.timestamp_begin].max(
            axis=-1, keepdims=True
        )
        mask[:, : self.tokenizer.timestamp_begin] = mx.where(
            timestamp_logprob > max_text_token_logprob,
            -mx.inf,
            mask[:, : self.tokenizer.timestamp_begin],
        )
        return logits + mask


class DecodingTask(_upstream.DecodingTask):
    """Upstream's task with beam search, the filters above and per-beam audio features.

    Overridden: ``__init__`` (picks a beam decoder for ``beam_size``, builds this
    module's ``Inference`` and ``ApplyTimestampRules``, adds
    ``SuppressBlankAfterTimestamp``), ``_verify_options`` (``beam_scorer``
    checks) and ``run`` (repeats each audio's features ``n_group`` times before
    the decode loop). Everything else is inherited unchanged: initial and
    suppressed tokens, the encoder pass, language detection, the decode loop.
    """

    def __init__(self, model: "Whisper", options: DecodingOptions):
        self.model = model

        language = options.language or "en"
        tokenizer = get_tokenizer(
            model.is_multilingual,
            num_languages=model.num_languages,
            language=language,
            task=options.task,
        )
        self.tokenizer: Tokenizer = tokenizer
        self.options: DecodingOptions = self._verify_options(options)  # pyright: ignore[reportIncompatibleVariableOverride]  (our subclass)

        self.n_group: int = options.beam_size or options.best_of or 1
        self.n_ctx: int = model.dims.n_text_ctx
        self.sample_len: int = options.sample_len or model.dims.n_text_ctx // 2

        self.sot_sequence: tuple[int] = tokenizer.sot_sequence
        if self.options.without_timestamps:
            self.sot_sequence = tokenizer.sot_sequence_including_notimestamps

        self.initial_tokens: tuple[int] = self._get_initial_tokens()
        self.sample_begin: int = len(self.initial_tokens)
        self.sot_index: int = self.initial_tokens.index(tokenizer.sot)

        # inference: implements the forward pass through the decoder, including kv caching
        self.inference: Inference = Inference(model, self.n_group)  # pyright: ignore[reportIncompatibleVariableOverride]  (our subclass)

        # sequence ranker: implements how to rank a group of sampled sequences
        self.sequence_ranker = MaximumLikelihoodRanker(options.length_penalty)

        # decoder: implements how to select the next tokens, given the autoregressive distribution
        if options.beam_size is not None:
            if self.options.beam_scorer == "tf":
                self.decoder = TFBeamSearchDecoder(
                    options.beam_size,
                    tokenizer.eot,
                    self.inference,
                    self.sample_begin,
                    max_length=self.n_ctx,
                )
                # TFBeamSearchDecoder returns candidates pre-sorted by
                # normalized score, so rank by position; MaximumLikelihoodRanker
                # is for raw accumulated log-probs and normalizes at rank time.
                self.sequence_ranker = PresortedRanker()
            else:
                self.decoder = BeamSearchDecoder(
                    options.beam_size,
                    tokenizer.eot,
                    self.inference,
                    options.patience,
                )
        else:
            self.decoder = GreedyDecoder(options.temperature, tokenizer.eot)

        # logit filters: applies various rules to suppress or penalize certain tokens
        self.logit_filters = []
        if self.options.suppress_blank:
            self.logit_filters.append(
                SuppressBlank(self.tokenizer, self.sample_begin, model.dims.n_vocab)
            )
        if self.options.suppress_blank_after_timestamp:
            self.logit_filters.append(
                SuppressBlankAfterTimestamp(
                    self.tokenizer, self.sample_begin, model.dims.n_vocab
                )
            )
        if self.options.suppress_tokens:
            self.logit_filters.append(
                SuppressTokens(self._get_suppress_tokens(), model.dims.n_vocab)
            )

        if not options.without_timestamps:
            precision = CHUNK_LENGTH / model.dims.n_audio_ctx  # usually 0.02 seconds
            max_initial_timestamp_index = None
            if options.max_initial_timestamp:
                max_initial_timestamp_index = round(
                    options.max_initial_timestamp / precision
                )
            self.logit_filters.append(
                ApplyTimestampRules(
                    tokenizer, self.sample_begin, max_initial_timestamp_index
                )
            )

    def _verify_options(self, options: DecodingOptions) -> DecodingOptions:  # pyright: ignore[reportIncompatibleMethodOverride]  (our subclass)
        # explicit base call (not super()): it never uses self, and callers may pass None.
        # It only checks: it returns the options it was given.
        _upstream.DecodingTask._verify_options(self, options)
        if options.beam_scorer not in ("openai", "tf"):
            raise ValueError(
                f"beam_scorer must be 'openai' or 'tf', got {options.beam_scorer!r}"
            )
        if options.beam_scorer == "tf":
            if options.beam_size is None:
                raise ValueError("beam_scorer='tf' requires beam_size to be given")
            if options.patience is not None:
                raise ValueError(
                    "beam_scorer='tf' has no patience: TF stops via an early-stop "
                    "heuristic on the finished scores, not a finished-candidate count"
                )
        return options

    def _main_loop(self, audio_features: mx.array, tokens: mx.array):
        """Upstream's sampling loop, minus work whose result is thrown away.

        - Only the logits rows that are used are cast to float32 (the last
          position, and the SOT position for the no-speech probability on the
          first step), not the whole ``(n_batch, n_prompt, n_vocab)`` array.
        - Upstream runs one step past completion (a look-ahead that lets the
          greedy decoder overlap the next step with the completion check). The
          greedy path keeps it. The beam decoders sync every step anyway, so
          the look-ahead only costs a decoder pass; it is skipped unless the
          decoder says its ``update`` could still change the finished set
          (``lookahead_matters``), which keeps the output identical.
        """
        n_batch = tokens.shape[0]
        sum_logprobs = mx.zeros(n_batch)
        beam = (
            self.decoder
            if isinstance(self.decoder, (BeamSearchDecoder, TFBeamSearchDecoder))
            else None
        )

        def _step(inputs, tokens, sum_logprobs):
            pre_logits = self.inference.forward(inputs, audio_features)
            logits = pre_logits[:, -1].astype(mx.float32)
            for logit_filter in self.logit_filters:
                logits = logit_filter.apply(logits, tokens)
            tokens, completed, sum_logprobs = self.decoder.update(
                tokens, logits, sum_logprobs
            )
            return tokens, completed, sum_logprobs, pre_logits

        tokens, completed, sum_logprobs, pre_logits = _step(
            tokens, tokens, sum_logprobs
        )
        if self.tokenizer.no_speech is not None:  # compute no_speech_probs
            sot_logits = pre_logits[:, self.sot_index].astype(mx.float32)
            probs_at_sot = mx.softmax(sot_logits, axis=-1)
            no_speech_probs = probs_at_sot[:, self.tokenizer.no_speech]
        else:
            no_speech_probs = mx.full(n_batch, mx.nan)
        del pre_logits
        mx.async_eval(completed, tokens, sum_logprobs, no_speech_probs)

        for _ in range(1, self.sample_len):
            if tokens.shape[-1] > self.n_ctx:
                break
            if beam is not None:
                if completed:
                    if beam.lookahead_matters():
                        _step(tokens[:, -1:], tokens, sum_logprobs)
                    break
                tokens, completed, sum_logprobs, _ = _step(
                    tokens[:, -1:], tokens, sum_logprobs
                )
                continue

            next_tokens, next_completed, next_sum_logprobs, _ = _step(
                tokens[:, -1:], tokens, sum_logprobs
            )
            mx.async_eval(next_completed, next_tokens, next_sum_logprobs)
            if completed:
                break
            tokens = next_tokens
            completed = next_completed
            sum_logprobs = next_sum_logprobs

        return tokens, sum_logprobs, no_speech_probs

    def run(self, mel: mx.array) -> list[DecodingResult]:
        self.inference.reset()
        self.decoder.reset()
        tokenizer: Tokenizer = self.tokenizer
        n_audio: int = mel.shape[0]

        audio_features: mx.array = self._get_audio_features(mel)  # encoder forward pass
        tokens = mx.broadcast_to(
            mx.array(self.initial_tokens), (n_audio, len(self.initial_tokens))
        )

        # detect language if requested, overwriting the language token
        languages, language_probs = self._detect_language(audio_features, tokens)
        languages = cast(
            "list[str]", languages
        )  # detected when options.language is None
        if self.options.task == "lang_id":
            assert language_probs is not None  # always detected for lang_id
            return [
                DecodingResult(
                    audio_features=features, language=language, language_probs=probs
                )
                for features, language, probs in zip(
                    audio_features, languages, language_probs, strict=True
                )
            ]

        # repeat tokens by the group size, for beam search or best-of-n sampling;
        # the audio features stay one row per audio (Inference broadcasts them)
        if self.n_group > 1:
            tokens = mx.expand_dims(tokens, 1)
            tokens = mx.broadcast_to(
                tokens, [n_audio, self.n_group, len(self.initial_tokens)]
            )
            tokens = tokens.reshape((n_audio * self.n_group, len(self.initial_tokens)))

        # call the main sampling loop
        tokens, sum_logprobs, no_speech_probs = self._main_loop(audio_features, tokens)

        # reshape the tensors to have (n_audio, n_group) as the first two dimensions
        no_speech_probs = no_speech_probs[:: self.n_group]
        assert audio_features.shape[0] == len(no_speech_probs) == n_audio

        tokens = tokens.reshape(n_audio, self.n_group, -1)
        sum_logprobs = sum_logprobs.reshape(n_audio, self.n_group)

        # get the final candidates for each group, and slice between the first sampled token
        # and EOT (every decoder returns arrays; upstream's annotation says lists)
        candidates, scores = cast(
            "tuple[mx.array, mx.array]", self.decoder.finalize(tokens, sum_logprobs)
        )
        candidates = candidates[:, :, self.sample_begin :]

        # eval and convert to list
        mx.eval(candidates, scores, no_speech_probs)
        groups = cast("list[list[list[int]]]", candidates.tolist())
        group_scores = cast("list[list[float]]", scores.tolist())
        no_speech = cast("list[float]", no_speech_probs.tolist())
        # a TF-scorer candidate finalized at max_length has no EOT (as in
        # transformers): keep all of its tokens
        groups = [
            [t[: t.index(tokenizer.eot)] if tokenizer.eot in t else t for t in g]
            for g in groups
        ]

        # select the top-ranked sample in each group (rankers take int lists, whatever
        # upstream's annotation says)
        selected = self.sequence_ranker.rank(groups, group_scores)  # pyright: ignore[reportArgumentType]
        best: list[list[int]] = [g[i] for i, g in zip(selected, groups, strict=True)]
        texts: list[str] = [tokenizer.decode(t).strip() for t in best]

        best_scores: list[float] = [
            lp[i] for i, lp in zip(selected, group_scores, strict=True)
        ]
        avg_logprobs: list[float] = [
            lp / (len(t) + 1) for t, lp in zip(best, best_scores, strict=True)
        ]

        fields = (texts, languages, best, audio_features, avg_logprobs, no_speech)
        if len(set(map(len, fields))) != 1:
            raise RuntimeError(f"inconsistent result lengths: {list(map(len, fields))}")

        return [
            DecodingResult(
                audio_features=features,
                language=language,
                tokens=tokens,
                text=text,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                temperature=self.options.temperature,
                compression_ratio=compression_ratio(text),
            )
            for text, language, tokens, features, avg_logprob, no_speech_prob in zip(
                *fields, strict=True
            )
        ]


def decode(
    model: "Whisper",
    mel: mx.array,
    options: DecodingOptions = DecodingOptions(),
    **kwargs,
) -> DecodingResult | list[DecodingResult]:
    """
    Performs decoding of 30-second audio segment(s), provided as Mel spectrogram(s).

    Parameters
    ----------
    model: Whisper
        the Whisper model instance

    mel: mx.array, shape = (80, 3000) or (*, 80, 3000)
        An array containing the Mel spectrogram(s)

    options: DecodingOptions
        A dataclass that contains all necessary options for decoding 30-second segments

    Returns
    -------
    result: Union[DecodingResult, List[DecodingResult]]
        The result(s) of decoding contained in `DecodingResult` dataclass instance(s)
    """
    if single := mel.ndim == 2:  # noqa: PLR2004  (one (n_mels, n_frames) mel)
        mel = mel[None]

    if kwargs:
        options = replace(options, **kwargs)

    result = DecodingTask(model, options).run(mel)
    return result[0] if single else result
