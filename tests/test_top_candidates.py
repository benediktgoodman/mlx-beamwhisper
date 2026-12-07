"""The beam decoders' GPU top-k path must select exactly what the numpy path selects.

``TopCandidates`` finds each row's best log-probs on the GPU and flags the rows
where that selection is provably the same as openai-whisper's
``np.argpartition`` + ``argsort`` over the whole vocabulary; other rows (and, for
the TF scorer, whole audios) go back to the numpy code. These tests run full
multi-step searches twice, once as is and once with every row forced onto the
numpy path, and require identical tokens, scores, KV reorders and finalized
candidates. The logits are rounded to float16 (as the model's are), with heavy
ties, plus rows with -inf masks.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_beamwhisper import decoding


EOT = 50257
N_VOCAB = 51866
SAMPLE_BEGIN = 4


class RecordingInference:
    def __init__(self):
        self.calls = []

    def rearrange_kv_cache(self, source_indices):
        self.calls.append(list(source_indices))


def make_logits(rng, n_batch, step, coarse):
    """float16-rounded logits; ``coarse`` quantizes harder so ties are everywhere."""
    x = rng.normal(size=(n_batch, N_VOCAB)) * 3
    if coarse:
        x = np.round(x * 2) / 2
    x[:, EOT] += step * 0.6  # finish beams at different steps
    if step % 3 == 1:
        x[0, : N_VOCAB // 2] = -np.inf  # a masked row
    if step % 4 == 2:
        x[:, 100:110] = x[:, 100:101]  # identical top values across a run of tokens
        x[:, 100:110] += 12
    return mx.array(x.astype(np.float16).astype(np.float32))


def run_search(
    make_decoder, n_audio, beam_size, seed, coarse, force_numpy, monkeypatch
):
    if force_numpy:
        original_init = decoding.TopCandidates.__init__

        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.exact[:] = False
            self.has_nan[:] = True

        monkeypatch.setattr(decoding.TopCandidates, "__init__", init)
    rng = np.random.default_rng(seed)
    inference = RecordingInference()
    decoder = make_decoder(beam_size, inference)
    n_batch = n_audio * beam_size
    tokens = mx.array(np.tile(np.arange(SAMPLE_BEGIN), (n_batch, 1)))
    sum_logprobs = mx.zeros(n_batch)
    trace = []
    for step in range(12):
        tokens, completed, sum_logprobs = decoder.update(
            tokens, make_logits(rng, n_batch, step, coarse), sum_logprobs
        )
        trace.append((np.array(tokens).tolist(), np.array(sum_logprobs).tolist()))
        if completed:
            break
    out_tokens, out_scores = decoder.finalize(
        tokens.reshape(n_audio, beam_size, -1), sum_logprobs.reshape(n_audio, beam_size)
    )
    monkeypatch.undo()
    return (
        trace,
        inference.calls,
        np.array(out_tokens).tolist(),
        np.array(out_scores).tolist(),
    )


DECODERS = {
    "openai": lambda b, inf: decoding.BeamSearchDecoder(b, EOT, inf),
    "openai-patience": lambda b, inf: decoding.BeamSearchDecoder(
        b, EOT, inf, patience=2.0
    ),
    "tf": lambda b, inf: decoding.TFBeamSearchDecoder(b, EOT, inf, SAMPLE_BEGIN),
}


@pytest.mark.parametrize("decoder", list(DECODERS))
@pytest.mark.parametrize("n_audio,beam_size", [(1, 5), (2, 5), (1, 2), (3, 3)])
@pytest.mark.parametrize("coarse", [False, True])
def test_fast_path_matches_numpy_path(decoder, n_audio, beam_size, coarse, monkeypatch):
    for seed in range(3):
        fast = run_search(
            DECODERS[decoder], n_audio, beam_size, seed, coarse, False, monkeypatch
        )
        slow = run_search(
            DECODERS[decoder], n_audio, beam_size, seed, coarse, True, monkeypatch
        )
        assert fast == slow


def test_exact_flag_rejects_ties_and_nan():
    logits = mx.array(
        np.array(
            [
                [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],  # strictly decreasing: exact
                [5.0, 4.0, 4.0, 2.0, 1.0, 0.0],  # tie inside the top 3: not exact
                [5.0, 4.0, np.nan, 2.0, 1.0, 0.0],  # NaN: not exact
            ],
            dtype=np.float32,
        )
    )
    top = decoding.TopCandidates(logits, mx.zeros(3), 3)
    assert top.exact.tolist() == [True, False, False]
    assert top.indices[0].tolist() == [0, 1, 2]
