"""Quick sanity: one-ply vs depth-2 scores for a checkpoint (fix verification)."""

from __future__ import annotations

import argparse

import numpy as np

from takeiteasy.az.agent import NeuralAgent
from takeiteasy.eval.benchmark import make_sequences
from takeiteasy.game import GameState


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/evolution_v2/best.pt")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=424242)
    p.add_argument("--configs", default="1:4:0,2:6:0,2:6:3")
    args = p.parse_args()
    seqs = make_sequences(args.episodes, seed=args.seed)
    for spec in args.configs.split(","):
        depth, width, endgame = (int(x) for x in spec.split(":"))
        agent = NeuralAgent.load(
            args.checkpoint,
            search_depth=depth,
            search_width=width,
            endgame_limit=endgame,
        )
        scores = []
        for seq in seqs:
            state = GameState.new(draw_sequence=seq)
            while not state.done:
                state.place(agent.act(state))
            scores.append(state.score())
        scores = np.array(scores)
        print(
            f"depth={depth} width={width} endgame={endgame}: mean {scores.mean():.2f} "
            f"std {scores.std():.1f} p10 {np.percentile(scores, 10):.0f} max {scores.max()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
