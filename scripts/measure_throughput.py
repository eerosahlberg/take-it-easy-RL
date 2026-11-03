"""Measure raw self-play throughput of the vectorised batch simulator."""

from __future__ import annotations

import time

import numpy as np

from takeiteasy.numpy_batch import BatchGame


def run(n: int, rounds: int = 5, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for _ in range(rounds):
        game = BatchGame(n, rng=np.random.default_rng(seed))
        while not game.done:
            mask = game.mask()
            choice = np.argmax(mask * rng.random(mask.shape), axis=1)
            game.place(choice)
    elapsed = time.perf_counter() - start
    return n * rounds / elapsed


if __name__ == "__main__":
    print(f"{'batch':>7}{'games/s':>12}{'games/min':>12}{'steps/s':>12}")
    for n in (256, 1024, 4096, 16384):
        rate = run(n)
        print(f"{n:>7}{rate:>12,.0f}{rate * 60:>12,.0f}{rate * 19:>12,.0f}")
