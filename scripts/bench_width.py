"""Sweep the search width for one checkpoint on shared draws.

The play-time search expands only the top ``width`` cells by the policy prior, so
``width`` is how much the prior is trusted.  For the flat MLP the sweet spot is
width 6 (wider *hurts*: `w6 > w10 > w14`); for the relational prior wider keeps
helping, which is the whole reason to prefer it.  This script makes that curve
explicit and reports per-round stats and match-level head-to-head against the
first (or a chosen) width.
"""

from __future__ import annotations

import argparse

from takeiteasy.az.agent import NeuralAgent
from takeiteasy.eval.benchmark import make_sequences, run_benchmark
from takeiteasy.eval.match import match_head_to_head, match_stats, match_summary

__all__ = ["main"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Width sweep for a checkpoint")
    parser.add_argument("--checkpoint", default="checkpoints/relational_long/best.pt")
    parser.add_argument("--widths", default="6,8,10,12,14")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--risk", type=float, default=0.0)
    parser.add_argument(
        "--chance-samples",
        type=int,
        default=0,
        help="draws sampled per chance node beyond the root (0 = exact; needed for depth>=3)",
    )
    parser.add_argument("--endgame-limit", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--reference-width",
        type=int,
        default=None,
        help="width to compare against (default: first)",
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    sequences = make_sequences(args.episodes, seed=args.seed)
    widths = [int(w) for w in args.widths.split(",")]
    reference_width = args.reference_width if args.reference_width is not None else widths[0]

    results = {}
    for width in widths:
        agent = NeuralAgent.load(
            args.checkpoint,
            name=f"w{width}",
            search_depth=args.depth,
            search_width=width,
            search_chance_samples=args.chance_samples,
            risk=args.risk,
            endgame_limit=args.endgame_limit,
        )
        result = run_benchmark(agent, sequences, name=f"w{width}")
        results[width] = result
        print(
            f"w{width:<2d} mean {result.mean:6.2f} std {result.std:5.2f} "
            f"p10 {result.percentile(10):4.0f} p90 {result.percentile(90):4.0f}"
        )

    print()
    print(match_summary([match_stats(results[w], rounds=args.rounds) for w in widths]))
    print()
    reference = results[reference_width]
    for width in widths:
        if width == reference_width:
            continue
        h2h = match_head_to_head(results[width], reference, rounds=args.rounds)
        print(
            f"w{width} vs w{reference_width}: win {h2h['wins']:.3f} loss {h2h['losses']:.3f} "
            f"margin {h2h['mean_margin']:+.2f}"
        )


if __name__ == "__main__":
    main()
