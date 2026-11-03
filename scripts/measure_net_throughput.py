"""Measure self-play throughput with the policy/value net in the loop.

This is the number that decides how much training is affordable: one network
evaluation per placement, 19 placements per game.
"""

from __future__ import annotations

import argparse
import time

import torch

from takeiteasy.az.net import PolicyValueNet
from takeiteasy.numpy_batch import BatchGame


def run(net: PolicyValueNet, n: int, rounds: int = 3, hidden: int = 256) -> float:
    game = BatchGame(n)
    start = time.perf_counter()
    games_done = 0
    for _ in range(rounds):
        game = BatchGame(n)
        while not game.done:
            obs = torch.from_numpy(game.observation())
            mask = torch.from_numpy(game.mask())
            with torch.no_grad():
                probs = net.masked_probabilities(obs, mask)
            choice = torch.multinomial(probs, 1).numpy().reshape(-1)
            game.place(choice)
        games_done += n
    elapsed = time.perf_counter() - start
    return games_done / elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=0, help="0 = leave default")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    for hidden, depth in ((128, 2), (256, 3), (512, 3)):
        net = PolicyValueNet(hidden=hidden, depth=depth)
        print(f"\nhidden={hidden} depth={depth} params={net.parameter_count():,}")
        print(f"{'batch':>7}{'games/s':>10}{'games/min':>12}{'sec/1k games':>14}")
        for n in (256, 1024, 4096):
            rate = run(net, n, hidden=hidden)
            print(
                f"{n:>7}{rate:>10,.0f}{rate * 60:>12,.0f}{1000 / rate:>14.1f}"
            )


if __name__ == "__main__":
    main()
