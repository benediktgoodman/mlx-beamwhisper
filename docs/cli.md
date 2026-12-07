# Command line

The package installs two commands: `mlx-beamwhisper` transcribes audio, and
`mlx-beamwhisper-convert` converts model checkpoints.

## `mlx-beamwhisper`

```sh
mlx-beamwhisper AUDIO [AUDIO ...] [OPTIONS]
```

It is upstream mlx-whisper's command line, with the same flags and output writers, but it
transcribes with mlx-beamwhisper and adds this package's options. The default model is
`mlx-community/whisper-turbo`.

```sh
mlx-beamwhisper speech.mp3 --model mlx-community/whisper-large-v3-mlx \
    --language no --beam-size 5 -f srt -o out/
```

Run `mlx-beamwhisper --help` for every flag.

### Output

| Flag | Default | Description |
|---|---|---|
| `--output-dir`, `-o` | `.` | Directory to write the outputs to |
| `--output-format`, `-f` | `txt` | `txt`, `vtt`, `srt`, `tsv`, `json` or `all` |
| `--output-name` | the audio file's name | Name of the output files, before the extension |
| `--verbose` | `True` | Print progress and each decoded segment |

Subtitle formats also take `--max-line-width`, `--max-line-count`, `--max-words-per-line` and
`--highlight-words`. These need `--word-timestamps True`.

### Decoding

| Flag | Default | Description |
|---|---|---|
| `--model` | `mlx-community/whisper-turbo` | Model directory or Hugging Face repo id |
| `--language` | detected | Language spoken in the audio |
| `--task` | `transcribe` | `transcribe` or `translate` (to English) |
| `--beam-size` | `None` | Beams for beam search at temperature 0; `None` decodes greedily |
| `--beam-scorer` | `openai` | `openai` (openai-whisper's beam search) or `tf` (transformers' `_beam_search`) |
| `--patience` | `None` | Beam search patience, `openai` scorer only |
| `--temperature` | `0` | Sampling temperature |
| `--best-of` | `5` | Samples drawn per window at temperatures above 0 |
| `--initial-prompt` | `None` | Text prompt for the first window |
| `--condition-on-previous-text` | `True` | Give the previous window's text to the next window |
| `--word-timestamps` | `False` | Add word-level timestamps |
| `--fp16` | `True` | Run in float16; `False` runs in float32 |

### Long-form

| Flag | Default | Description |
|---|---|---|
| `--long-form` | `sequential` | `sequential` (openai-whisper's loop) or `chunked` (overlapping windows in batches) |
| `--chunk-length-s` | `28.0` | Chunked: window length in seconds, at most 30 |
| `--stride-length-s` | `10.0` | Chunked: overlap in seconds on each side of a window |
| `--batch-size` | `4` | Chunked: windows decoded together |
| `--early-end-resume-s` | `None` | Sequential: resume after an early window end if more than this many seconds are left |
| `--silence-padding` | `False` | Pad the last window with log-mel silence instead of zeros |
| `--clip-timestamps` | `0` | Parts of the audio to transcribe, as `start,end,start,end,...` in seconds |

### Quality checks and memory

| Flag | Default | Description |
|---|---|---|
| `--compression-ratio-threshold` | `2.4` | A decode with a higher gzip compression ratio counts as failed |
| `--logprob-threshold` | `-1.0` | A decode with a lower average log probability counts as failed |
| `--no-speech-threshold` | `0.6` | A window with a higher no-speech probability counts as silent |
| `--hallucination-silence-threshold` | `None` | With word timestamps, skip silences longer than this around likely hallucinations |
| `--cache-limit-mb` | `1024` | MLX buffer cache limit in MB; `None` leaves MLX's own |

See the [guides](guides/beam-search.md) and the [API reference](reference.md) for what each
option does.

## `mlx-beamwhisper-convert`

```sh
mlx-beamwhisper-convert SOURCE OUTPUT [--dtype float16|float32]
```

Converts the Whisper checkpoint `SOURCE` to an MLX model in the directory `OUTPUT`. `SOURCE` is
an OpenAI model name (e.g. `large-v3`), a Hugging Face repo id (e.g. `NbAiLab/nb-whisper-large`),
or a local Hugging Face directory or OpenAI `.pt` file.

| Flag | Default | Description |
|---|---|---|
| `--dtype` | `float16` | Data type of the saved weights |

See [Models](guides/models.md).
