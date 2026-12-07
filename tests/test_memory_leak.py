"""Leak regression: repeated decodes on a tiny random model must not grow memory.

After a warm-up, every decode must leave MLX active memory where it found it,
and the ``DecodingTask``, its beam decoder and its ``Inference`` (which owns the
KV cache) must be freed by reference counting alone. The garbage collector is
disabled throughout, so an object that only a reference cycle keeps alive shows
up as a failure instead of being quietly collected later.

This checks active memory only. The MLX buffer cache is expected to grow up
to its limit; ``benchmarking/bench_memory.py --mode cache-sweep`` measures that.
"""

from __future__ import annotations

import gc
import weakref

import mlx.core as mx
import pytest

from mlx_beamwhisper import decoding


N_WARMUP = 2
N_RUNS = 5
SLACK_BYTES = 256 * 1024  # a leaked (5, n_vocab) float32 logits array is ~1 MB


def decode_once(module, model, features) -> dict[str, weakref.ref]:
    """Run one beam-search decode and return weak references to its objects."""
    options = module.DecodingOptions(language="en", beam_size=5, fp16=False)
    task = module.DecodingTask(model, options)
    refs = {
        "DecodingTask": weakref.ref(task),
        "BeamSearchDecoder": weakref.ref(task.decoder),
        "Inference": weakref.ref(task.inference),
    }
    results = task.run(features)
    assert len(results) == features.shape[0]
    del task, results
    return refs


@pytest.mark.parametrize("module", [pytest.param(decoding, id="dict")])
def test_repeated_decodes_do_not_leak(module, tiny_model, audio_features):
    features = audio_features[:1]
    gc.collect()
    gc.disable()
    try:
        for _ in range(N_WARMUP):
            decode_once(module, tiny_model, features)
        mx.synchronize()
        baseline = mx.get_active_memory()

        for run in range(N_RUNS):
            refs = decode_once(module, tiny_model, features)
            alive = [name for name, ref in refs.items() if ref() is not None]
            assert not alive, f"run {run}: {alive} still alive without gc"

            mx.synchronize()
            growth = mx.get_active_memory() - baseline
            assert growth <= SLACK_BYTES, (
                f"run {run}: MLX active memory {growth / 1024:.0f} KiB above "
                f"the post-warm-up baseline"
            )
    finally:
        gc.enable()
