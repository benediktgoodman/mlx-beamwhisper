# Copyright © 2023-2024 Apple Inc. (adapted from mlx-examples' whisper/convert.py)
"""Convert a Whisper checkpoint to an MLX model directory (``config.json`` and
``weights.safetensors``) that ``transcribe(path_or_hf_repo=...)`` loads.

The source can be an OpenAI model name (``large-v3``), a Hugging Face repo id
(``NbAiLab/nb-whisper-large``) or a local Hugging Face directory or OpenAI ``.pt`` file.
Checkpoints in ``model*.safetensors`` (sharded too) load with MLX; OpenAI ``.pt`` files and
``pytorch_model.bin`` load with torch, which is imported only for those.

Command line: ``mlx-beamwhisper-convert SOURCE OUTPUT [--dtype float16|float32]``.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import click
import mlx.core as mx
from mlx.utils import tree_flatten
from tqdm import tqdm

from .whisper import ModelDimensions, Whisper


DOWNLOAD_ROOT = Path.home() / ".cache" / "whisper"
CONV_WEIGHT_NDIM = 3  # conv1d weights: torch (out, in, width), MLX (out, width, in)

_MODELS = {
    "tiny.en": "https://openaipublic.azureedge.net/main/whisper/models/d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03/tiny.en.pt",
    "tiny": "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt",
    "base.en": "https://openaipublic.azureedge.net/main/whisper/models/25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead/base.en.pt",
    "base": "https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt",
    "small.en": "https://openaipublic.azureedge.net/main/whisper/models/f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872/small.en.pt",
    "small": "https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt",
    "medium.en": "https://openaipublic.azureedge.net/main/whisper/models/d7440d1dc186f76616474e0ff0b3b6b879abc9d1a4926b7adfa41db2d497ab4f/medium.en.pt",
    "medium": "https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt",
    "large-v1": "https://openaipublic.azureedge.net/main/whisper/models/e4b87e7e0bf463eb8e6956e646f1e277e901512310def2c24bf0e11bd3c28e9a/large-v1.pt",
    "large-v2": "https://openaipublic.azureedge.net/main/whisper/models/81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt",
    "large-v3": "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt",
    "large": "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt",
    "large-v3-turbo": "https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt",
    "turbo": "https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt",
}

# base85-encoded (n_layers, n_heads) boolean arrays indicating the cross-attention heads that are
# highly correlated to the word-level timing, i.e. the alignment between audio and text tokens.
_ALIGNMENT_HEADS = {
    "tiny.en": b"ABzY8J1N>@0{>%R00Bk>$p{7v037`oCl~+#00",
    "tiny": b"ABzY8bu8Lr0{>%RKn9Fp%m@SkK7Kt=7ytkO",
    "base.en": b"ABzY8;40c<0{>%RzzG;p*o+Vo09|#PsxSZm00",
    "base": b"ABzY8KQ!870{>%RzyTQH3`Q^yNP!>##QT-<FaQ7m",
    "small.en": b"ABzY8>?_)10{>%RpeA61k&I|OI3I$65C{;;pbCHh0B{qLQ;+}v00",
    "small": b"ABzY8DmU6=0{>%Rpa?J`kvJ6qF(V^F86#Xh7JUGMK}P<N0000",
    "medium.en": b"ABzY8usPae0{>%R7<zz_OvQ{)4kMa0BMw6u5rT}kRKX;$NfYBv00*Hl@qhsU00",
    "medium": b"ABzY8B0Jh+0{>%R7}kK1fFL7w6%<-Pf*t^=N)Qr&0RR9",
    "large-v1": b"ABzY8r9j$a0{>%R7#4sLmoOs{s)o3~84-RPdcFk!JR<kSfC2yj",
    "large-v2": b"ABzY8zd+h!0{>%R7=D0pU<_bnWW*tkYAhobTNnu$jnkEkXqp)j;w1Tzk)UH3X%SZd&fFZ2fC2yj",
    "large-v3": b"ABzY8gWO1E0{>%R7(9S+Kn!D~%ngiGaR?*L!iJG9p-nab0JQ=-{D1-g00",
    "large": b"ABzY8gWO1E0{>%R7(9S+Kn!D~%ngiGaR?*L!iJG9p-nab0JQ=-{D1-g00",
    "large-v3-turbo": b"ABzY8j^C+e0{>%RARaKHP%t(lGR*)0g!tONPyhe`",
    "turbo": b"ABzY8j^C+e0{>%RARaKHP%t(lGR*)0g!tONPyhe`",
}


def _download(url: str, root: Path) -> Path:
    """Download an OpenAI checkpoint once, checking its SHA256."""
    root.mkdir(parents=True, exist_ok=True)
    expected_sha256 = url.split("/")[-2]
    target = root / Path(url).name
    if target.exists() and not target.is_file():
        raise RuntimeError(f"{target} exists and is not a regular file")
    if target.is_file():
        if hashlib.sha256(target.read_bytes()).hexdigest() == expected_sha256:
            return target
        warnings.warn(
            f"{target} exists, but its SHA256 checksum does not match; downloading again",
            stacklevel=2,
        )

    with (
        urllib.request.urlopen(url) as source,
        target.open("wb") as output,
        tqdm(
            total=int(source.info().get("Content-Length")),
            ncols=80,
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar,
    ):
        while buffer := source.read(8192):
            output.write(buffer)
            bar.update(len(buffer))

    if hashlib.sha256(target.read_bytes()).hexdigest() != expected_sha256:
        raise RuntimeError(
            "The model was downloaded but its SHA256 checksum does not match; retry."
        )
    return target


def hf_to_pt(
    weights: dict[str, Any], config: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Hugging Face weight names and config, as OpenAI's checkpoint has them."""
    config = {
        "n_mels": config["num_mel_bins"],
        "n_audio_ctx": config["max_source_positions"],
        "n_audio_state": config["d_model"],
        "n_audio_head": config["encoder_attention_heads"],
        "n_audio_layer": config["encoder_layers"],
        "n_vocab": config["vocab_size"],
        "n_text_ctx": config["max_target_positions"],
        "n_text_state": config["d_model"],
        "n_text_head": config["decoder_attention_heads"],
        "n_text_layer": config["decoder_layers"],
    }
    renames = (
        ("model.", ""),
        (".layers", ".blocks"),
        (".self_attn", ".attn"),
        (".attn_layer_norm", ".attn_ln"),
        (".encoder_attn.", ".cross_attn."),
        (".encoder_attn_layer_norm", ".cross_attn_ln"),
        (".final_layer_norm", ".mlp_ln"),
        (".q_proj", ".query"),
        (".k_proj", ".key"),
        (".v_proj", ".value"),
        (".out_proj", ".out"),
        (".fc1", ".mlp1"),
        (".fc2", ".mlp2"),
        ("embed_positions.weight", "positional_embedding"),
        ("decoder.embed_tokens", "decoder.token_embedding"),
        ("encoder.layer_norm", "encoder.ln_post"),
        ("decoder.layer_norm", "decoder.ln"),
    )

    def remap(k: str) -> str:
        for old, new in renames:
            k = k.replace(old, new)
        return k

    weights.pop("proj_out.weight", None)  # shared with the token embedding
    return {remap(k): v for k, v in weights.items()}, config


def load_weights_and_config(
    name_or_path: str, download_root: Path = DOWNLOAD_ROOT
) -> tuple[dict[str, Any], dict[str, Any], bytes | None]:
    """Weights (OpenAI names), dimensions and alignment heads of a checkpoint."""
    alignment_heads = None
    if name_or_path in _MODELS:
        alignment_heads = _ALIGNMENT_HEADS[name_or_path]
        path = _download(_MODELS[name_or_path], download_root)
    elif Path(name_or_path).exists():
        path = Path(name_or_path)
    else:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        path = Path(
            snapshot_download(
                repo_id=name_or_path,
                allow_patterns=[
                    "*.json",
                    "pytorch_model.bin",
                    "model*.safetensors",
                    "*.txt",
                ],
            )
        )

    if path.suffix == ".pt":
        import torch  # noqa: PLC0415  (slow to import; only these checkpoints need it)

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return checkpoint["model_state_dict"], checkpoint["dims"], alignment_heads

    if (path / "pytorch_model.bin").is_file():
        import torch  # noqa: PLC0415

        weights = torch.load(path / "pytorch_model.bin", map_location="cpu")
    else:  # model.safetensors, or shards model-0000N-of-0000M.safetensors
        weights = {}
        for shard in sorted(path.glob("model*.safetensors")):
            weights.update(cast("dict[str, mx.array]", mx.load(str(shard))))
        if not weights:
            raise FileNotFoundError(
                f"no model*.safetensors or pytorch_model.bin in {path}"
            )
    config = json.loads((path / "config.json").read_text())
    return *hf_to_pt(weights, config), alignment_heads


def convert(name_or_path: str, dtype: mx.Dtype = mx.float16) -> Whisper:
    """An MLX ``Whisper`` with the checkpoint's weights, cast to ``dtype``."""

    def remap(key: str, value: Any) -> tuple[str, mx.array]:
        key = key.replace("mlp.0", "mlp1").replace("mlp.2", "mlp2")
        if "conv" in key and value.ndim == CONV_WEIGHT_NDIM:
            value = value.swapaxes(1, 2)
        if not isinstance(value, mx.array):  # a torch tensor
            value = mx.array(value.detach())
        return key, value.astype(dtype)

    weights, config, alignment_heads = load_weights_and_config(name_or_path)
    weights.pop("encoder.positional_embedding", None)
    model = Whisper(ModelDimensions(**config), dtype)
    model.load_weights([remap(k, v) for k, v in weights.items()], strict=False)
    if alignment_heads is not None:
        model.set_alignment_heads(alignment_heads)
    return model


def save(model: Whisper, output: Path) -> None:
    """``config.json`` and ``weights.safetensors``, as ``load_model`` reads them."""
    output.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(output / "weights.safetensors"), dict(tree_flatten(model.parameters()))
    )
    config = {**asdict(model.dims), "model_type": "whisper"}
    (output / "config.json").write_text(json.dumps(config, indent=4))


@click.command()
@click.argument("source")
@click.argument("output", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--dtype",
    type=click.Choice(["float16", "float32"]),
    default="float16",
    show_default=True,
    help="Data type of the saved weights.",
)
def main(source: str, output: Path, dtype: str) -> None:
    """Convert the Whisper checkpoint SOURCE to an MLX model in the directory OUTPUT.

    SOURCE is an OpenAI model name (e.g. large-v3), a Hugging Face repo id
    (e.g. NbAiLab/nb-whisper-large), or a local Hugging Face directory or OpenAI
    .pt file.
    """
    click.echo(f"Converting {source} ...")
    save(convert(source, dtype=getattr(mx, dtype)), output)
    click.echo(f"Saved to {output.resolve()}")


if __name__ == "__main__":
    main()
