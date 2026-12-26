# Changelog

## Unreleased

### Changed

- **License: MIT → MITNC-1.1** (MIT + No Capture License). Text and data mining
  rights are expressly reserved against entities that train foundation models on
  third-party works while restricting research access or gating capabilities.
  This is a source-available license, not OSI open source. See `LICENSE` for the
  full text.

## 1.0.3

### Changed

- **No ffmpeg install needed:** audio files are decoded with PyAV (new dependency `av`),
  whose wheels bundle FFmpeg's libraries, instead of by running the `ffmpeg` binary. This
  covers `transcribe()` given a path and the CLI, including `-` for stdin. The waveform
  matches the ffmpeg CLI's to within one 16-bit step on WAV, FLAC, MP3 and Opus.
  `mlx_beamwhisper.audio` is now this package's module: it re-exports upstream's, and its
  `load_audio` also takes path-like and binary file objects. Audio piped to `-` that can't be
  read from a stream (such as an MP4 with its index at the end) now raises an error instead
  of transcribing silence.
- **Tested before publishing:** a release is published only after its wheel passes the test
  suite on Apple silicon with Python 3.11, 3.12, 3.13 and 3.14. A second run on Python 3.11
  uses the lowest versions of the direct dependencies that `pyproject.toml` allows. The file
  uploaded to PyPI is the same one that was tested.
- **Source layout:** the package moved to `src/mlx_beamwhisper/`. The installed package is
  unchanged. Only the sdist layout differs.

### Internal

- **CI on pull requests and `main`:** runs lint (ruff, zizmor), type checks (basedpyright), a
  docs build, and the wheel tests above. A weekly run tests against the newest dependency
  releases instead of `uv.lock`.
- **pre-commit hooks:** on commit: `uv.lock` check, ruff and zizmor. On push: basedpyright and
  pytest. Install with `uv run pre-commit install`.
- **Dependabot** now also updates `uv.lock`. New releases of actions and packages must be at
  least 7 days old before Dependabot proposes them.
- **Audio decoding tests** compare PyAV's output with the ffmpeg CLI's, using the ffmpeg
  binary from `imageio-ffmpeg` (test dependency group), so they also run in CI.

## 1.0.2

### Fixed

- **`beam_scorer="tf"` no longer crashes on max-length candidates:** a candidate finalized at
  `max_length` has no EOT, as in transformers, and `DecodingTask.run` failed on it with
  `ValueError: list.index(x): x not in list`. Such candidates are now kept whole. This happens
  with long `condition_on_previous_text` prompts and repetition loops.

## 1.0.1

First release on PyPI. Built on `mlx-whisper` 0.4.3.

### Added

- **Beam search:** set `beam_size` to decode with beam search at temperature 0. Two
  implementations, picked with `beam_scorer`:
    - `"openai"` (default): openai-whisper's decoder, with `patience`
    - `"tf"`: a port of transformers' `_beam_search` (5.12.1 semantics)
- **Chunked long-form decoding:** `long_form="chunked"` decodes overlapping windows in batches
  and joins them where their texts agree. Configured with `chunk_length_s`, `stride_length_s`
  and `batch_size`.
- **`early_end_resume_s`:** in sequential mode, resumes decoding after a window ends early,
  instead of skipping the rest of the window.
- **`silence_padding`:** pads the last window with log-mel silence, as Hugging Face's feature
  extractor does, instead of zeros.
- **`cache_limit_mb`:** limits MLX's buffer cache, 1024 MB by default.
- **Argument validation:** `transcribe()` checks its arguments and raises before the model is
  loaded.
- **`mlx-beamwhisper` CLI:** upstream's flags and output formats, plus the options above.
- **`mlx-beamwhisper-convert`:** converts Hugging Face (including sharded safetensors) and
  OpenAI checkpoints to MLX.

### Changed

- **Lower memory use:** the decoder projects cross-attention keys and values once per audio
  window instead of once per beam.
