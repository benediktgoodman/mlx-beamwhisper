"""mlx-beamwhisper: beam search and long-form fixes on top of mlx-whisper.

Upstream mlx-whisper (pinned in pyproject.toml) supplies the model, tokenizer,
word timing and writers. This package overrides decoding (``decoding``,
``whisper.Whisper``), model loading (``load_models``), audio file decoding
(``audio``) and ``transcribe``, and adds
chunked long-form decoding (``chunked``).
"""

from . import audio, decoding, load_models
from ._version import __version__
from .transcribe import transcribe
