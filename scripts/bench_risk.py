"""Compare risk settings and checkpoints on shared draws, at the match level.

The interesting question for *Take It Easy* is not the mean score but who **wins
matches**: every player faces the same tile stream, a match is several rounds
summed, and the per-round score has a wide spread, so a slightly lower mean with
a much tighter tail can win more matches.  This script scores a reference agent
and several candidates on identical sequences and reports

* per-round ``mean``/``std``/``p10`` and
* match-level win/loss/tie against the reference over ``--rounds`` rounds.

Candidates vary the **risk** knob of the search/self-play value (``0`` = mean,
``>0`` = lower CVaR-like tail).  With a distributional checkpoint the risk knob
is meaningful; with a scalar checkpoint ``risk`` is ignored.
"""

from __future__ import annotations

import argparse

from takeiteasy.az.agent import NeuralAgent
from takeiteasy.eval.benchmark import make_sequences, run_benchmark
from takeiteasy.eval.match import match_head_to_head, match_stats, match_summary


def _agent(path: str, depth: int, width: int, endgame: int, risk: float, name: str) -> NeuralAgent:
    return NeuralAgent.load(
        path, name=name, search_depth=depth, search_width=width, endgame_limit=endgame, risk=risk
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Risk / consistency benchmark")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--endgame-limit", type=int, default=0)
    parser.add_argument("--reference", default="checkpoints/evolution_v2/best.pt")
    parser.add_argument("--candidate", default="checkpoints/quantile/best.pt")
    parser.add_argument("--risks", default="0.0,0.5,1.0,-0.5")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    sequences = make_sequences(args.episodes, seed=args.seed)

    reference = run_benchmark(
        _agent(args.reference, args.depth, args.width, args.endgame_limit, 0.0, "ref"),
        sequences,
        name="ref",
    )
    print(
        f"reference {args.reference} d{args.depth}w{args.width}e{args.endgame_limit}: "
        f"mean {reference.mean:.2f} std {reference.std:.2f} p10 {reference.percentile(10):.0f}"
    )

    scores = [match_stats(reference, rounds=args.rounds)]
    results = [reference]
    for risk in [float(x) for x in args.risks.split(",")]:
        name = f"cand-r{risk:+.1f}"
        result = run_benchmark(
            _agent(args.candidate, args.depth, args.width, args.endgame_limit, risk, name),
            sequences,
            name=name,
        )
        results.append(result)
        scores.append(match_stats(result, rounds=args.rounds))
        print(
            f"{name}: round mean {result.mean:.2f} std {result.std:.2f} "
            f"p10 {result.percentile(10):.0f}"
        )

    print()
    print(match_summary(scores))
    print()
    for result in results[1:]:
        h2h = match_head_to_head(result, reference, rounds=args.rounds)
        print(
            f"{result.name} vs ref: win {h2h['wins']:.3f} loss {h2h['losses']:.3f} "
            f"tie {h2h['ties']:.3f} | margin {h2h['mean_margin']:+6.2f} "
            f"(p10 {h2h['p10_margin']:+.0f}, worst {h2h['worst_margin']:+.0f})"
        )


if __name__ == "__main__":
    main()
