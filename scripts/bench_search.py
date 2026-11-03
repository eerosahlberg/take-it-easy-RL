"""Benchmark depth-limited expectimax (value-net leaves) on shared draws."""

from __future__ import annotations

import argparse
import time

import numpy as np

from takeiteasy.az.net import PolicyValueNet
from takeiteasy.az.search import SearchConfig, search_move
from takeiteasy.eval.benchmark import make_sequences
from takeiteasy.game import GameState


def load(path: str) -> PolicyValueNet:
    import torch

    d = torch.load(path, map_location="cpu", weights_only=False)
    c = d["config"]
    net = PolicyValueNet(input_size=c["input_size"], hidden=c["hidden"], depth=c["depth"])
    net.load_state_dict(d["state_dict"])
    net.eval()
    return net


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/evolution_v2/best.pt")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=424242)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--width", type=int, default=4)
    args = p.parse_args()

    net = load(args.checkpoint)
    seqs = make_sequences(args.episodes, seed=args.seed)
    config = SearchConfig(depth=args.depth, width=args.width)
    scores = np.empty(len(seqs), dtype=np.int64)
    t0 = time.perf_counter()
    for i, seq in enumerate(seqs):
        state = GameState.new(draw_sequence=seq)
        while not state.done:
            bag_bits = state.in_bag.copy()
            bag_bits[state.current] = False
            cell = search_move(net, state.cells, bag_bits, int(state.current), config)
            state.place(cell)
        scores[i] = state.score()
    dt = time.perf_counter() - t0
    print(
        f"search depth={args.depth} width={args.width}: mean {scores.mean():.2f} "
        f"std {scores.std():.2f} p10 {np.percentile(scores,10):.0f} "
        f"max {scores.max()} ({dt:.1f}s, {60*len(scores)/dt:.0f} games/min)"
    )


if __name__ == "__main__":
    main()
