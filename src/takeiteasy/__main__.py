"""``python -m takeiteasy <command>`` entry point.

Commands mirror the console scripts: ``play``, ``bench``, ``train``, ``league``.
"""

from __future__ import annotations

import sys

from .cli import (
    bench_main,
    evolve_main,
    league_main,
    match_main,
    play_main,
    train_main,
    visualize_main,
)

COMMANDS = {
    "play": play_main,
    "bench": bench_main,
    "train": train_main,
    "evolve": evolve_main,
    "league": league_main,
    "match": match_main,
    "visualize": visualize_main,
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print("usage: python -m takeiteasy {" + ",".join(COMMANDS) + "} [options]")
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"unknown command {command!r}; choose from {', '.join(COMMANDS)}")
        return 2
    return COMMANDS[command](rest)


if __name__ == "__main__":
    raise SystemExit(main())
