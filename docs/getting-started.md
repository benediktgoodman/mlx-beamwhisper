# Getting started

## Install the package

```sh
pip install mlx-beamwhisper
# or
uv add mlx-beamwhisper
```


## Your first transcription

```python
import mlx_beamwhisper

result = mlx_beamwhisper.transcribe("speech.mp3")
print(result["text"])
```

The first call downloads the default model, `mlx-community/whisper-turbo`, from the Hugging
Face Hub. The model is then kept in memory, so later calls with the same model and precision
don't load it again.

## Choose a model

`path_or_hf_repo` takes a Hugging Face repo id with MLX weights, or a local directory:

```python
result = mlx_beamwhisper.transcribe(
    "speech.mp3",
    path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
)
```

The model has to be **MLX-converted**. The [MLX Community](https://huggingface.co/mlx-community)
on the Hub has many pre-converted Whisper models. To use any other checkpoint, convert it first:
see [Models](guides/models.md).

## Set the language

Without `language`, Whisper detects it from the first 30 seconds. If you know the language,
set it. This avoids misdetections and skips the detection pass:

```python
result = mlx_beamwhisper.transcribe("speech.mp3", language="no")
```

`task="translate"` translates the speech to English instead of transcribing it.

## Read the result

`transcribe()` returns a dict:

```python
result["text"]       # the whole transcript
result["language"]   # the language code used (detected if not given)
result["segments"]   # a list of segment dicts
```

Each segment has `start` and `end` (in seconds), `text`, `tokens`, and the decoding statistics
`avg_logprob`, `compression_ratio` and `no_speech_prob`:

```python
for seg in result["segments"]:
    print(f"[{seg['start']:7.2f} -> {seg['end']:7.2f}] {seg['text']}")
```

## Word timestamps

```python
result = mlx_beamwhisper.transcribe("speech.mp3", word_timestamps=True)
for word in result["segments"][0]["words"]:
    print(word["word"], word["start"], word["end"], word["probability"])
```

## Progress output

`verbose=True` prints each segment as it's decoded, `verbose=False` shows a progress bar, and
the default `verbose=None` prints nothing.

## Next steps

- [Beam search](guides/beam-search.md): better accuracy, especially in languages with compound
  nouns
- [Long-form audio](guides/long-form.md): recordings longer than 30 seconds
- [API reference](reference.md): every parameter of `transcribe()`
