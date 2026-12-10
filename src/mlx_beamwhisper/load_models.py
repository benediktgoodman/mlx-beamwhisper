"""Build a :class:`whisper.Whisper` from an MLX model directory or a HF Hub repo id."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx import nn
from mlx.utils import tree_unflatten

from . import whisper


# Weight file names in the order they are preferred.
_WEIGHT_FILE_NAMES = ("model.safetensors", "weights.safetensors", "weights.npz")


def _model_directory(path_or_hf_repo: str) -> Path:
    """The local directory if it exists, else the cached HF Hub snapshot for the repo id."""
    local = Path(path_or_hf_repo)
    if local.is_dir():
        return local
    return Path(snapshot_download(repo_id=path_or_hf_repo))


def _read_config(model_dir: Path) -> tuple[whisper.ModelDimensions, dict | None]:
    """Parse ``config.json`` into model dimensions plus the optional quantization spec."""
    raw = json.loads((model_dir / "config.json").read_text())
    quantization = raw.pop("quantization", None)
    raw.pop("model_type", None)
    return whisper.ModelDimensions(**raw), quantization


def _weights_path(model_dir: Path) -> Path:
    for name in _WEIGHT_FILE_NAMES:
        candidate = model_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"no model weights in {model_dir}: expected one of {_WEIGHT_FILE_NAMES}"
    )


def load_model(path_or_hf_repo: str, dtype: mx.Dtype = mx.float32) -> whisper.Whisper:
    """Load the MLX Whisper model referenced by ``path_or_hf_repo``.

    A local path must point at a directory with ``config.json`` and a weights
    file (``model.safetensors``, ``weights.safetensors`` or ``weights.npz``);
    anything else is treated as a Hugging Face repo id and downloaded. The
    returned model's floating-point parameters are cast to ``dtype``.
    """
    model_dir = _model_directory(path_or_hf_repo)
    dims, quantization = _read_config(model_dir)

    # mx.load returns a flat {name: array} mapping for both .safetensors and .npz.
    stored_weights = cast("dict[str, mx.array]", mx.load(str(_weights_path(model_dir))))

    model = whisper.Whisper(dims, dtype)

    if quantization is not None:

        def has_quantization_stats(path: str, module: nn.Module) -> bool:
            return (
                isinstance(module, (nn.Linear, nn.Embedding))
                and f"{path}.scales" in stored_weights
            )

        nn.quantize(model, **quantization, class_predicate=has_quantization_stats)

    model.update(tree_unflatten(list(stored_weights.items())))
    # The arrays on disk keep their saved precision (fp16 for most published
    # checkpoints), so re-cast the floating-point parameters after loading.
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model
