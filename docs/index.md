# mlx-beamwhisper

Whisper speech recognition on Apple silicon, built on [MLX](https://github.com/ml-explore/mlx).
It takes [`mlx-whisper`](https://github.com/ml-explore/mlx-examples/tree/main/whisper) and adds
the pieces it is missing:

<div class="grid cards" markdown>

-   :lucide-git-branch: **Working beam search**

    ---

    Set `beam_size` and get real beam search at temperature 0. There are two
    implementations: openai-whisper's decoder, and a port of the transformers `_beam_search`.

    [:octicons-arrow-right-24: Beam search](guides/beam-search.md)

-   :lucide-audio-waveform: **Long-form decoding**

    ---

    `long_form="chunked"` decodes overlapping windows in batches and joins them where their
    texts agree. It skips far fewer words than the sequential loop.

    [:octicons-arrow-right-24: Long-form audio](guides/long-form.md)

-   :lucide-package: **Model conversion**

    ---

    Convert any Whisper checkpoint (from Hugging Face or OpenAI, sharded or not) to an MLX model
    with one command.

    [:octicons-arrow-right-24: Models](guides/models.md)

-   :lucide-terminal: **Drop-in CLI**

    ---

    `mlx-beamwhisper` takes upstream mlx-whisper's flags and output formats (txt, srt, vtt,
    tsv, json), plus this package's options.

    [:octicons-arrow-right-24: Command line](cli.md)

</div>

## Install

```sh
pip install mlx-beamwhisper
# or
uv add mlx-beamwhisper
```

You need Python 3.11+ on Apple silicon. To read audio files you also need
[ffmpeg](getting-started.md#install-ffmpeg).

## Transcribe

```python
import mlx_beamwhisper

result = mlx_beamwhisper.transcribe(
    "speech.mp3",
    path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
    language="no",
    beam_size=5,
)
print(result["text"])
```

From the command line, the same thing as subtitles:

```sh
mlx-beamwhisper speech.mp3 --model mlx-community/whisper-large-v3-mlx \
    --language no --beam-size 5 -f srt -o out/
```

Next: [Getting started](getting-started.md).
