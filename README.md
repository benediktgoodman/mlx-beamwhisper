# mlx-beamwhisper

Speech recognition with Whisper in MLX with functioning beam-search, and multiple beam-scorer algorithms for faster and better long-form transcriptions in languages with compounding nouns. Builds on [`mlx_whisper`](https://github.com/ml-explore/mlx-examples/tree/main/whisper).

**Documentation: <https://benediktgoodman.github.io/mlx-beamwhisper/>**

### Setup

Install [`ffmpeg`](https://ffmpeg.org/) and make sure the `ffmpeg` command is in
your `PATH`:

```zsh
# on macOS using Homebrew (https://brew.sh/)
brew install ffmpeg
ffmpeg -version # check installed version
```

ffmpeg is only needed to decode audio files. When you pass a file path to
`transcribe()` (or use the `mlx-beamwhisper` CLI), the pinned `mlx-whisper`
dependency shells out to the `ffmpeg` binary to load the file and resample it
to 16 kHz mono. Passing an already-decoded 16 kHz mono waveform
(`np.ndarray` or `mx.array`) instead of a path does not require ffmpeg.

Install the package from PyPI (Python 3.11+, Apple silicon):

```sh
pip install mlx-beamwhisper
# or
uv add mlx-beamwhisper
```

### Run

#### API

Transcribe audio with:

```python
import mlx_beamwhisper
from pathlib import Path

speech_file = Path("speech.mp3").as_posix()
text = mlx_beamwhisper.transcribe(speech_file)["text"]
```

The default model is "mlx-community/whisper-turbo". Choose the model by
setting `path_or_hf_repo`. For example:

```python
result = mlx_beamwhisper.transcribe(speech_file, path_or_hf_repo="models/large")
```

> **Note:** The `path_or_hf_repo` parameter must reference an **MLX-converted model**.
> When using a local path (e.g., `"models/large"`), it must point to a directory
> containing MLX model files (`config.json` plus `model.safetensors`,
> `weights.safetensors` or `weights.npz`).

The `path_or_hf_repo` can also point to an MLX-style Whisper model on the
Hugging Face Hub. In this case, the model will be automatically downloaded.
A [collection of pre-converted Whisper
models](https://huggingface.co/mlx-community/whisper-large-v3-mlx)
are in the Hugging Face MLX Community.

The `transcribe` function also supports word-level timestamps. You can generate
these with:

```python
output = mlx_beamwhisper.transcribe(speech_file, word_timestamps=True)
print(output["segments"][0]["words"])
```

#### Beam Search

For improved accuracy in for example Norwegian, you can use beam search decoding by setting `beam_size` to a value greater than 1:

```python
import mlx_beamwhisper

result = mlx_beamwhisper.transcribe(
    "audio.mp3",
    path_or_hf_repo="models/mlx/large",  # path to folder containing .npz model file and config.json
    language="no",  # ensures the model doesnt' try to guess your input language, defaults to en if not specified
    task="transcribe",
    temperature=0.0,
    beam_size=5,
)
print(result["text"])
```

Higher `beam_size` values (e.g., 3, 5) provide fewer token drops, but increase repetitions and runtime. The default `beam_size` is 1 (greedy decoding). The `temperature` parameter can be used to control randomness in the output, with lower values producing more deterministic results.

Two beam-search implementations are available through `beam_scorer`
(requires `beam_size`):

- `"openai"` (default) — the classic decoder: each beam proposes its top
  `beam_size + 1` candidates, and the search stops after
  `beam_size * patience` finished candidates. `patience` (default 1.0)
  widens that stop count (arxiv:2204.05424).
- `"tf"` — transformers' refactored `_beam_search` (pinned to 5.12.1
  semantics): a global top-`2 * beam_size` candidate pool, EOS candidates
  only finalized when they rank within the top `beam_size` of the pool, and
  an early-stop heuristic decides when the running beams can no longer
  improve on the finished scores. There is no patience equivalent; passing
  both raises.

```python
result = mlx_beamwhisper.transcribe(
    "audio.mp3",
    path_or_hf_repo="models/mlx/large",
    language="no",
    beam_size=5,
    patience=2.0,  # openai scorer only
    # beam_scorer="tf",  # transformers 5.12.1 semantics instead
)
```

#### Command line

`mlx-beamwhisper` takes upstream mlx-whisper's flags and output formats, plus this
package's options (`--beam-size`, `--beam-scorer`, `--long-form`, ...):

```sh
mlx-beamwhisper speech.mp3 --model models/mlx/large --language no --beam-size 5 -f srt -o out/
```

Run `mlx-beamwhisper --help` for all flags.

To see more transcription options use:

```
>>> help(mlx_beamwhisper.transcribe)
```

Or see [Transcribe Function Parameters](#transcribe-function-parameters) in this README.

### Converting models

> [!TIP]
> Skip the conversion step by using pre-converted checkpoints from the Hugging
> Face Hub. There are a few available in the [MLX
> Community](https://huggingface.co/mlx-community) organization.

Convert a Whisper checkpoint to an MLX model with `mlx-beamwhisper-convert`. The
source can be a Hugging Face repo id, a local Hugging Face model directory (sharded
`model-0000N-of-0000M.safetensors` work too), an OpenAI model name such as `large-v3`,
or an OpenAI `.pt` file:

```sh
mlx-beamwhisper-convert NbAiLab/nb-whisper-large models/mlx/nb-whisper-large
mlx-beamwhisper-convert /path/to/hf/model models/mlx/model --dtype float32
```

The output directory gets `config.json` and `weights.safetensors`; pass it as
`path_or_hf_repo` (or `--model`). `--dtype` is `float16` (default) or `float32`.

The same from Python:

```python
from pathlib import Path
from mlx_beamwhisper.convert import convert, save

save(convert("NbAiLab/nb-whisper-large"), Path("models/mlx/nb-whisper-large"))
```

### Transcribe Function Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `audio` | `Union[str, np.ndarray, mx.array]` | Path to audio file or audio waveform |
| `path_or_hf_repo` | `str` | Local path to MLX model or HF Hub repo (default: `"mlx-community/whisper-turbo"`) |
| `verbose` | `Optional[bool]` | `True` = detailed output, `False` = minimal, `None` = silent |
| `temperature` | `Union[float, Tuple[float, ...]]` | Sampling temperature; tuple enables fallback on failures (default: `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`) |
| `beam_size` | `Union[int, None]` | Number of beams for beam search; `None` = greedy decoding |
| `beam_scorer` | `str` | Beam-search implementation (requires `beam_size`): `"openai"` (classic decoder, default) or `"tf"` (transformers 5.12.1 semantics) |
| `patience` | `Optional[float]` | openai beam search: accumulate `beam_size * patience` finished candidates before stopping (default 1.0); invalid with `beam_scorer="tf"` |
| `language` | `str` | Language code (e.g., `"en"`, `"no"`); auto-detected if not specified |
| `task` | `str` | `"transcribe"` or `"translate"` (default: `"transcribe"`) |
| `compression_ratio_threshold` | `Optional[float]` | Skip if gzip ratio exceeds this (default: `2.4`) |
| `logprob_threshold` | `Optional[float]` | Skip if avg log probability below this (default: `-1.0`) |
| `no_speech_threshold` | `Optional[float]` | Mark as silent if no_speech probability exceeds this (default: `0.6`) |
| `condition_on_previous_text` | `bool` | Use previous output as prompt for next window (default: `True`) |
| `initial_prompt` | `Optional[str]` | Text prompt for first window to guide transcription |
| `word_timestamps` | `bool` | Extract word-level timestamps (default: `False`) |
| `prepend_punctuations` | `str` | Punctuation to merge with next word |
| `append_punctuations` | `str` | Punctuation to merge with previous word |
| `hallucination_silence_threshold` | `Optional[float]` | Skip silence longer than threshold when hallucination detected |
| `clip_timestamps` | `Union[str, List[float]]` | Comma-separated timestamps for clips (e.g., `"0,10,20,30"`) |
| `silence_padding` | `bool` | Pad the last window with log-mel silence (as Hugging Face's feature extractor does) instead of zeros (default: `False`) |
| `cache_limit_mb` | `Optional[float]` | MLX buffer cache limit in MB, process-wide; `None` leaves MLX's own (default: `1024`) |
| `early_end_resume_s` | `Optional[float]` | Resume after a window ends early if more than this many seconds of it are left (default: `None`) |
| `long_form` | `str` | Audio over 30 s: `"sequential"` (openai-whisper's loop, default) or `"chunked"` (overlapping windows decoded in batches) |
| `chunk_length_s` | `float` | Chunked: window length in seconds, at most 30 (default: `28.0`) |
| `stride_length_s` | `float` | Chunked: overlap in seconds on each side of a window (default: `10.0`) |
| `batch_size` | `int` | Chunked: windows decoded together (default: `4`) |
| `fp16` | `bool` | Use float16 precision; `False` for float32 (default: `True`) |

### Return Value

The `transcribe` function returns a dictionary with:

| Key | Type | Description |
|-----|------|-------------|
| `text` | `str` | The complete transcribed text |
| `segments` | `List[dict]` | Segment-level details (timestamps, text, tokens, metadata) |
| `language` | `str` | Detected language code (if `language` not specified) |

[^1]: Refer to the [arXiv paper](https://arxiv.org/abs/2212.04356), [blog post](https://openai.com/research/whisper), and [code](https://github.com/openai/whisper) for more details.
