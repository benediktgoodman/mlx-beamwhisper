"""Shared fixtures: a tiny random-weight Whisper for end-to-end decoder tests.

The model keeps the real multilingual vocabulary (so token ids, EOT and the
timestamp range match production) and the real audio context of 1500 frames
(so timestamp precision is 0.02 s and ``max_initial_timestamp=1.0`` allows 50
timestamps). Everything else is as small as possible so a full beam-search
decode takes well under a second.

Tests feed pre-encoded audio features of shape ``(n_audio, 1500, 64)`` straight
into ``DecodingTask.run``; ``_get_audio_features`` recognises that shape and
skips the encoder.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from mlx_beamwhisper.whisper import ModelDimensions, Whisper


TINY_DIMS = ModelDimensions(
    n_mels=80,
    n_audio_ctx=1500,
    n_audio_state=64,
    n_audio_head=2,
    n_audio_layer=1,
    n_vocab=51865,  # multilingual, 99 languages
    n_text_ctx=64,
    n_text_state=64,
    n_text_head=2,
    n_text_layer=2,
)


@pytest.fixture(scope="session")
def tiny_model() -> Whisper:
    """Float32 Whisper with seeded random weights. Use ``fp16=False`` with it."""
    mx.random.seed(0)
    model = Whisper(TINY_DIMS, dtype=mx.float32)
    mx.eval(model.parameters())
    return model


@pytest.fixture(scope="session")
def audio_features() -> mx.array:
    """Two rows of random 'encoded audio'; slice ``[:1]`` for a single segment."""
    features = mx.random.normal(
        (2, TINY_DIMS.n_audio_ctx, TINY_DIMS.n_audio_state), key=mx.random.key(1)
    )
    mx.eval(features)
    return features
