"""The Whisper model from upstream mlx-whisper, bound to this package's decoding.

The network is upstream's, unchanged. Upstream binds ``Whisper.decode`` to
``mlx_whisper.decoding.decode``, which has no beam search; this subclass binds
it (and ``detect_language``) to ``mlx_beamwhisper.decoding`` instead.
``load_models.load_model`` builds this class.
"""

import mlx.core as mx
from mlx_whisper import whisper as _upstream
from mlx_whisper.whisper import ModelDimensions  # noqa: F401  (re-exported)

from . import decoding


class Whisper(_upstream.Whisper):
    detect_language = decoding.detect_language
    decode = decoding.decode

    def is_audio_features(self, x: mx.array) -> bool:
        """True if ``x`` is already encoded audio, ``(..., n_audio_ctx, n_audio_state)``
        (the test upstream's ``DecodingTask._get_audio_features`` uses)."""
        return x.shape[-2:] == (self.dims.n_audio_ctx, self.dims.n_audio_state)

    def forward_with_cross_qk(self, mel, tokens):
        """Upstream's, but ``mel`` may also be encoded audio features.

        Word timing (``mlx_whisper.timing.find_alignment``) calls this with the
        window it just decoded; passing that decode's features skips a second,
        identical encoder pass.
        """
        audio_features = mel if self.is_audio_features(mel) else self.encoder(mel)
        logits, _, cross_qk = self.decoder(tokens, audio_features)
        return logits, cross_qk
