# Long-form audio

Whisper sees 30 seconds of audio at a time. Longer recordings are split into windows, and
`long_form` decides how.

## Sequential (default)

`long_form="sequential"` is openai-whisper's loop. Each window starts where the previous one
ended, and the previous window's text is given to the next one as a prompt
(`condition_on_previous_text`).

The weak spot: when the model ends a window early, with a lone timestamp followed by end of
text, the loop treats the rest of the window as silence and skips it. On conversational audio
that often drops speech just before a speaker turn.

`early_end_resume_s` softens this. If it's set and more than that many seconds of the window
are left, decoding resumes from the early timestamp instead of skipping ahead:

```python
result = mlx_beamwhisper.transcribe("meeting.mp3", language="no", early_end_resume_s=5.0)
```

## Chunked

`long_form="chunked"` decodes overlapping windows independently, several at a time, then joins
neighbouring windows where their texts agree. Audio that one window gives up on is decoded
again by its neighbours, so far fewer words are skipped. Batching also makes it faster.

```python
result = mlx_beamwhisper.transcribe(
    "meeting.mp3",
    language="no",
    beam_size=5,
    long_form="chunked",
    chunk_length_s=28.0,   # window length, at most 30 s
    stride_length_s=10.0,  # overlap on each side of a window
    batch_size=4,          # windows decoded together
)
```

Windows start `chunk_length_s - 2 * stride_length_s` apart: every 8 seconds with the defaults.
More overlap means more decoding, and more chances to recover audio a neighbour skipped.

Memory grows with `batch_size * beam_size`. Lower `batch_size` if you run out.

### Differences from sequential mode

- Timestamps are estimates.
- Every window gets `initial_prompt`, but no window gets the previous window's text.
- Each segment has a `chunk` key: the index of the window it came from.
- `clip_timestamps`, `hallucination_silence_threshold` and `early_end_resume_s` must stay at
  their defaults. `transcribe()` raises `ValueError` otherwise, before loading the model.

## Which one to use

| | sequential | chunked |
|---|---|---|
| Skipped speech | more, especially at speaker turns | much less |
| Speed | one window at a time | windows decoded in batches |
| Timestamps | from the decoder | estimated |
| Context across windows | previous text as prompt | `initial_prompt` only |

For recordings of a few minutes or more, especially conversation, start with chunked.

## Padding the last window

The last window is usually shorter than 30 seconds. openai-whisper pads it with zeros, which
the model hears as steady noise. `silence_padding=True` pads it with log-mel frames of real
silence instead, as Hugging Face's feature extractor does. Use it with models fine-tuned on
Hugging Face features, such as nb-whisper.

## From the command line

```sh
mlx-beamwhisper meeting.mp3 --language no --beam-size 5 --long-form chunked --batch-size 4
```
