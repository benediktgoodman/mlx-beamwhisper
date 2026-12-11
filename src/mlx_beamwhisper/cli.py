"""Command line: upstream mlx-whisper's CLI (its flags and output writers), transcribing with
mlx-beamwhisper and with this package's options added: ``--beam-size``, ``--beam-scorer``,
``--long-form`` and the rest. Run ``mlx-beamwhisper --help``.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, TypeVar

from mlx_whisper import cli as _cli

from . import audio
from .transcribe import transcribe


if TYPE_CHECKING:
    from collections.abc import Callable


T = TypeVar("T")
_upstream_build_parser = _cli.build_parser


def _optional(kind: Callable[[str], T]) -> Callable[[str], T | None]:
    return lambda s: None if s == "None" else kind(s)


def _bool(s: str) -> bool:
    if s not in ("True", "False"):
        raise argparse.ArgumentTypeError(f"expected True or False, got {s}")
    return s == "True"


def build_parser() -> argparse.ArgumentParser:
    """Upstream's parser, with ``transcribe()``'s default model and its extra options."""
    parser = _upstream_build_parser()
    parser.set_defaults(model="mlx-community/whisper-turbo")
    group = parser.add_argument_group("mlx-beamwhisper")
    add = group.add_argument
    add(
        "--beam-size",
        type=_optional(int),
        default=None,
        help="beams for beam search at temperature 0; None decodes greedily",
    )
    add(
        "--beam-scorer",
        choices=["openai", "tf"],
        default="openai",
        help="beam search: openai-whisper's, or transformers' _beam_search",
    )
    add(
        "--long-form",
        choices=["sequential", "chunked"],
        default="sequential",
        help="audio over 30 s: openai-whisper's loop, or overlapping windows in batches",
    )
    add(
        "--chunk-length-s",
        type=float,
        default=28.0,
        help="chunked: window length in seconds (at most 30)",
    )
    add(
        "--stride-length-s",
        type=float,
        default=10.0,
        help="chunked: overlap in seconds on each side of a window",
    )
    add("--batch-size", type=int, default=4, help="chunked: windows decoded together")
    add(
        "--silence-padding",
        type=_bool,
        default=False,
        help="pad the last window with log-mel silence instead of zeros",
    )
    add(
        "--early-end-resume-s",
        type=_optional(float),
        default=None,
        help="resume after an early window end if more than this many seconds are left",
    )
    add(
        "--cache-limit-mb",
        type=_optional(float),
        default=1024,
        help="MLX buffer cache limit in MB; None leaves MLX's own",
    )
    return parser


def main() -> None:
    # upstream's main() calls the build_parser, transcribe and audio (for `-`, stdin) of
    # its own module
    _cli.build_parser = build_parser
    _cli.transcribe = transcribe
    _cli.audio = audio
    _cli.main()


if __name__ == "__main__":
    main()
