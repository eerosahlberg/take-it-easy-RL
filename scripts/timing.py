"""Per-game cost of the fast agents, and where a training iteration spends time.

Points per round is the primary performance metric: the standard game has no
player interaction, so an agent's mean score on a fixed, shared set of draw
sequences fully characterises its strength.  Head-to-head win rates are just a
second view of the same numbers.

The slow reference agents (expectimax, MCTS) are deliberately absent: they cost
roughly 1000x more per game and add nothing that points-per-round does not
already show.  They remain available in :mod:`takeiteasy.baselines` for
experiments.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from takeiteasy.az.agent import NeuralAgent
from takeiteasy.baselines import GreedyAgent, RandomAgent, play_round
from takeiteasy.eval.benchmark import make_sequences
from takeiteasy.game import GameState


def time_agent(agent, sequences) -> tuple[float, float]:
    """Return ``(mean points per round, seconds per game)``."""
    start = time.perf_counter()
    scores = [
        play_round(agent, GameState.new(draw_sequence=sequence)).score()
        for sequence in sequences
    ]
    elapsed = time.perf_counter() - start
    return float(np.mean(scores)), elapsed / len(sequences)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    args = parser.parse_args()
    torch.set_num_threads(4)

    sequences = make_sequences(args.games, seed=1)
    rows = [
        ("random", *time_agent(RandomAgent(0), sequences)),
        ("greedy", *time_agent(GreedyAgent(), sequences)),
    ]
    try:
        rows.append(
            (
                "neural (policy only)",
                *time_agent(NeuralAgent.load(args.checkpoint, lookahead=False), sequences),
            )
        )
        rows.append(
            (
                "neural (k=4 lookahead)",
                *time_agent(NeuralAgent.load(args.checkpoint), sequences),
            )
        )
    except FileNotFoundError:
        print(f"(no checkpoint at {args.checkpoint}; skipping neural rows)")

    print(f"{'agent':<22}{'points/round':>14}{'ms/game':>10}{'games/min':>12}")
    for name, mean, seconds in rows:
        print(f"{name:<22}{mean:14.2f}{seconds * 1000:10.1f}{60 / seconds:12,.0f}")


if __name__ == "__main__":
    main()
