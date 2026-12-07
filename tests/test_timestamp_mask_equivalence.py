"""``ApplyTimestampRules.apply`` (vectorized mask) must equal the per-row loop it replaced.

``LoopTimestampRules`` is the previous implementation, verbatim: a numpy mask
filled row by row in Python. The new one computes per-row ranges with numpy and
builds the mask on the GPU. Random token histories cover first steps, open and
closed timestamp pairs, rows without timestamps, and ``max_initial_timestamp``.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx_whisper.tokenizer import get_tokenizer

from mlx_beamwhisper import decoding


class LoopTimestampRules(decoding.ApplyTimestampRules):
    def apply(self, logits: mx.array, tokens: mx.array) -> mx.array:
        mask = np.zeros(logits.shape, np.float32)
        if self.tokenizer.no_timestamps is not None:
            mask[:, self.tokenizer.no_timestamps] = -np.inf
        tokens = tokens.tolist()
        for k in range(len(tokens)):
            seq = tokens[k][self.sample_begin :]
            last_was_timestamp = (
                len(seq) >= 1 and seq[-1] >= self.tokenizer.timestamp_begin
            )
            penultimate_was_timestamp = (
                len(seq) < 2 or seq[-2] >= self.tokenizer.timestamp_begin
            )
            if last_was_timestamp:
                if penultimate_was_timestamp:
                    mask[k, self.tokenizer.timestamp_begin :] = -np.inf
                else:
                    mask[k, : self.tokenizer.eot] = -np.inf
            timestamps = [v for v in seq if v >= self.tokenizer.timestamp_begin]
            if len(timestamps) > 0:
                if last_was_timestamp and not penultimate_was_timestamp:
                    last_timestamp = timestamps[-1]
                else:
                    last_timestamp = timestamps[-1] + 1
                mask[k, self.tokenizer.timestamp_begin : last_timestamp] = -np.inf
        if len(tokens[0]) == self.sample_begin:
            mask[:, : self.tokenizer.timestamp_begin] = -np.inf
            if self.max_initial_timestamp_index is not None:
                last_allowed = (
                    self.tokenizer.timestamp_begin + self.max_initial_timestamp_index
                )
                mask[:, last_allowed + 1 :] = -np.inf
        mask = mx.array(mask)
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


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(True, num_languages=100, language="no", task="transcribe")


def histories(tokenizer, rng, n_batch, n_sampled):
    tb = tokenizer.timestamp_begin
    out = np.empty((n_batch, n_sampled), np.int64)
    for k in range(n_batch):
        t = tb + int(rng.integers(0, 20))
        for i in range(n_sampled):
            r = rng.random()
            if r < 0.35:
                t = min(t + int(rng.integers(0, 40)), tb + 1500)
                out[k, i] = t
            else:
                out[k, i] = int(rng.integers(0, tokenizer.eot))
    return out


@pytest.mark.parametrize("max_initial", [None, 0, 50])
@pytest.mark.parametrize("n_sampled", [0, 1, 2, 3, 7, 30])
def test_vectorized_mask_matches_loop(tokenizer, max_initial, n_sampled) -> None:
    rng = np.random.default_rng(n_sampled * 10 + (max_initial or 0))
    sample_begin = 5
    new = decoding.ApplyTimestampRules(tokenizer, sample_begin, max_initial)
    old = LoopTimestampRules(tokenizer, sample_begin, max_initial)
    n_vocab = 51866
    for trial in range(10):
        n_batch = int(rng.integers(1, 12))
        prompt = rng.integers(0, tokenizer.eot, size=(n_batch, sample_begin))
        tokens = mx.array(
            np.concatenate(
                [prompt, histories(tokenizer, rng, n_batch, n_sampled)], axis=1
            )
        )
        logits = rng.normal(size=(n_batch, n_vocab)).astype(np.float32) * 4
        if trial % 2:
            logits[:, tokenizer.timestamp_begin :] += 6  # push the timestamp-mass rule
        logits = mx.array(logits.astype(np.float16).astype(np.float32))
        a, b = new.apply(logits, tokens), old.apply(logits, tokens)
        assert mx.array_equal(a, b, equal_nan=True).item()
