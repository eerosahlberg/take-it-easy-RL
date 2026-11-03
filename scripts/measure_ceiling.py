"""Measure the search ceiling: MCTS score as a function of simulation budget.

Run on a small number of shared draw sequences (MCTS is ~1000x slower than the
net), so this is a calibration of *what is reachable*, not a tight estimate.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from takeiteasy.baselines.mcts_policy import MCTSAgent, MCTSConfig
from takeiteasy.eval.benchmark import make_sequences


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=424242)
    p.add_argument("--sims", default="50,200")
    p.add_argument("--exact-limit", type=int, default=3)
    args = p.parse_args()

    seqs = make_sequences(args.episodes, seed=args.seed)
    for sims in [int(x) for x in args.sims.split(",")]:
        agent = MCTSAgent(
            MCTSConfig(simulations=sims, exact_limit=args.exact_limit), seed=args.seed
        )
        from takeiteasy.game import GameState

        t0 = time.perf_counter()
        scores = np.empty(len(seqs), dtype=np.int64)
        for i, seq in enumerate(seqs):
            state = GameState.new(draw_sequence=seq)
            while not state.done:
                state.place(agent.act(state))
            scores[i] = state.score()
        dt = time.perf_counter() - t0
        print(
            f"MCTS sims={sims:4d} exact_limit={args.exact_limit}: "
            f"mean {scores.mean():.1f} std {scores.std():.1f} "
            f"min {scores.min()} max {scores.max()} "
            f"({dt:.0f}s, {dt/len(seqs):.1f}s/game, scores={scores.tolist()})"
        )


if __name__ == "__main__":
    main()
