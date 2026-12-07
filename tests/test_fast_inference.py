"""``decoding.Inference.forward`` must give exactly upstream's decoder logits.

``Inference`` projects the cross-attention K/V once per audio (not per beam),
broadcasts it over each audio's beams, and caches K pre-scaled. These tests run
it next to upstream's ``TextDecoder`` (fed audio features repeated per beam, as
upstream's ``DecodingTask`` does, with a full KV gather on every reorder) over a
multi-step decode with prompts, random beam reorders and several batch shapes,
and require bit-identical logits at every step.

Matmul kernels are chosen by shape and dtype, so a check at toy sizes says
little about the real model: ``large_model`` has nb-whisper-large's widths (1280
state, 20 heads, 51866 vocab, 1500 audio frames) in float16, with two decoder
layers to keep it light.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_map

from mlx_beamwhisper.decoding import Inference
from mlx_beamwhisper.whisper import ModelDimensions, Whisper


LARGE_DIMS = ModelDimensions(
    n_mels=128,
    n_audio_ctx=1500,
    n_audio_state=1280,
    n_audio_head=20,
    n_audio_layer=1,
    n_vocab=51866,
    n_text_ctx=448,
    n_text_state=1280,
    n_text_head=20,
    n_text_layer=2,
)


@pytest.fixture(scope="module")
def large_model() -> Whisper:
    mx.random.seed(3)
    model = Whisper(LARGE_DIMS, dtype=mx.float16)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    return model


def run_both(model, dtype, n_audio, n_group, n_prompt, n_steps, seed):
    """Step upstream's decoder and ``Inference`` side by side; return the
    number of steps whose logits matched exactly, and the step count."""
    dims = model.dims
    rng = np.random.default_rng(seed)
    features = mx.random.normal(
        (n_audio, dims.n_audio_ctx, dims.n_audio_state), key=mx.random.key(seed)
    ).astype(dtype)
    n_batch = n_audio * n_group
    prompt = rng.integers(0, 50000, size=(n_audio, n_prompt))
    tokens = mx.array(np.repeat(prompt, n_group, axis=0))

    inference = Inference(model, n_group)
    ref_features = mx.repeat(features, n_group, axis=0)
    ref_cache = None
    matched = 0
    for step in range(n_steps):
        ref_logits, ref_cache, _ = model.decoder(
            tokens, ref_features, kv_cache=ref_cache
        )
        logits = inference.forward(tokens, features)
        matched += mx.array_equal(logits, ref_logits).item()
        # next step: random tokens and a random reorder within each audio
        tokens = mx.array(rng.integers(0, 50000, size=(n_batch, 1)))
        source = [
            a * n_group + int(j)
            for a in range(n_audio)
            for j in rng.integers(0, n_group, size=n_group)
        ]
        if step % 2 == 0 and n_group > 1:
            ref_cache = tree_map(lambda x, idx=source: x[idx], ref_cache)
            inference.rearrange_kv_cache(source)
    return matched, n_steps


@pytest.mark.parametrize(
    "n_audio,n_group,n_prompt",
    [
        (1, 1, 4),
        (1, 5, 4),
        (1, 5, 60),
        (1, 5, 228),
        (2, 5, 30),
        (4, 5, 7),
        (1, 2, 12),
        (3, 1, 9),
    ],
)
def test_large_dims_fp16_bit_identical(large_model, n_audio, n_group, n_prompt) -> None:
    matched, total = run_both(
        large_model, mx.float16, n_audio, n_group, n_prompt, n_steps=6, seed=n_prompt
    )
    assert matched == total


@pytest.mark.parametrize("n_audio,n_group,n_prompt", [(1, 1, 3), (1, 5, 3), (2, 5, 17)])
def test_tiny_fp32_bit_identical(tiny_model, n_audio, n_group, n_prompt) -> None:
    matched, total = run_both(
        tiny_model, mx.float32, n_audio, n_group, n_prompt, n_steps=8, seed=7
    )
    assert matched == total


def test_cross_kv_is_per_audio(large_model) -> None:
    """The cross-attention cache holds one row per audio, not one per beam."""
    features = mx.zeros((2, 1500, 1280), mx.float16)
    inference = Inference(large_model, n_group=5)
    inference.forward(mx.zeros((10, 3), mx.int32), features)
    for k, v in inference.cross_kv:
        assert k.shape[0] == v.shape[0] == 2
