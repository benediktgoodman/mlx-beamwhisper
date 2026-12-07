# Beam search

By default Whisper decodes greedily: at each step it takes the single most likely token. Beam
search keeps the `beam_size` best partial transcripts at each step and returns the best finished
one. It drops fewer tokens, which matters most in languages with long compound nouns such as
Norwegian, where a greedy decoder can truncate or split words.

## Turn it on

```python
import mlx_beamwhisper

result = mlx_beamwhisper.transcribe(
    "audio.mp3",
    path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
    language="no",
    beam_size=5,
)
```

`beam_size=None` (the default) decodes greedily. Values of 3 to 5 are typical. Higher values
drop fewer tokens but take longer, and can repeat text more often.

!!! note "Beam search runs at temperature 0"

    `temperature` is a tuple by default, `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`. Each window is first
    decoded at 0, with beam search if `beam_size` is set. If that decode fails the
    `compression_ratio_threshold` or `logprob_threshold` checks, the window is decoded again at
    the next temperature, by sampling. To always use beam search, pass
    `temperature=0.0`.

## Two scorers

`beam_scorer` picks the implementation. It only applies when `beam_size` is set.

=== "`openai` (default)"

    The classic openai-whisper decoder. Each beam proposes its top `beam_size + 1` candidates,
    and the search stops once it has `beam_size * patience` finished candidates.

    `patience` (default 1.0) makes it collect more finished candidates before stopping
    ([arXiv:2204.05424](https://arxiv.org/abs/2204.05424)):

    ```python
    result = mlx_beamwhisper.transcribe(
        "audio.mp3", language="no", beam_size=5, patience=2.0
    )
    ```

=== "`tf`"

    A port of transformers' refactored `_beam_search`, with the semantics of transformers 5.12.1:

    - candidates come from a global pool of the top `2 * beam_size`
    - a candidate that ends the text is only kept as finished if it ranks within the top
      `beam_size` of that pool
    - an early-stop heuristic ends the search when the running beams can no longer beat the
      finished ones

    It has no equivalent of `patience`, and passing both raises an error.

    ```python
    result = mlx_beamwhisper.transcribe(
        "audio.mp3", language="no", beam_size=5, beam_scorer="tf"
    )
    ```

Use `tf` when you want output that matches a transformers pipeline. Otherwise keep the default.

## Memory

Beam search decodes `beam_size` sequences per window, so it uses more GPU memory than greedy
decoding. mlx-beamwhisper projects the audio's cross-attention keys and values once per window,
not once per beam, and limits MLX's buffer cache to 1024 MB by default (`cache_limit_mb`).
Under MLX's own default that cache can grow to tens of GB with large models at beam 5. Set
`cache_limit_mb=None` to leave MLX's limit alone.

## From the command line

```sh
mlx-beamwhisper audio.mp3 --language no --beam-size 5 --patience 2.0
mlx-beamwhisper audio.mp3 --language no --beam-size 5 --beam-scorer tf
```
