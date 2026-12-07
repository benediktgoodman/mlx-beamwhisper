# Models

`transcribe(path_or_hf_repo=...)` and `--model` take an MLX-converted Whisper model: either a
Hugging Face repo id or a local directory.

## Pre-converted models

The [MLX Community](https://huggingface.co/mlx-community) on the Hugging Face Hub has
pre-converted Whisper models. Pass the repo id and the model downloads on first use:

```python
result = mlx_beamwhisper.transcribe(
    "speech.mp3", path_or_hf_repo="mlx-community/whisper-large-v3-mlx"
)
```

## Converting a checkpoint

`mlx-beamwhisper-convert` converts any Whisper checkpoint to an MLX model directory. The source
can be:

- a Hugging Face repo id, e.g. `NbAiLab/nb-whisper-large`
- a local Hugging Face model directory. Sharded `model-0000N-of-0000M.safetensors` files work
  too.
- an OpenAI model name, e.g. `large-v3`
- an OpenAI `.pt` file

```sh
mlx-beamwhisper-convert NbAiLab/nb-whisper-large models/mlx/nb-whisper-large
mlx-beamwhisper-convert large-v3 models/mlx/large-v3 --dtype float32
```

`--dtype` sets the precision of the saved weights: `float16` (default) or `float32`.

Checkpoints in `safetensors` load with MLX. OpenAI `.pt` files and `pytorch_model.bin` load with
PyTorch, which is imported only for those, so you need `torch` installed to convert them.

The same from Python:

```python
from pathlib import Path

from mlx_beamwhisper.convert import convert, save

save(convert("NbAiLab/nb-whisper-large"), Path("models/mlx/nb-whisper-large"))
```

## Local model directories

A local model directory contains:

- `config.json`: the model dimensions, plus an optional `quantization` entry
- one weights file: `model.safetensors`, `weights.safetensors` or `weights.npz`, preferred in
  that order

```python
result = mlx_beamwhisper.transcribe(
    "speech.mp3", path_or_hf_repo="models/mlx/nb-whisper-large"
)
```

If the path isn't an existing directory, it's treated as a Hugging Face repo id.

## Precision

The `fp16` decoding option (default `True`) runs the model in float16, and `fp16=False` runs it
in float32. This is separate from the precision the weights are stored in: they are cast when
loaded.

```python
result = mlx_beamwhisper.transcribe("speech.mp3", fp16=False)
```

A loaded model is cached per path and precision, so switching `fp16` loads the model again.
