"""Uniform-random placement -- the floor of the benchmark."""

from __future__ import annotations

import numpy as np

from ..game import GameState

__all__ = ["RandomAgent"]


class RandomAgent:
    """Places the tile on a uniformly random empty cell."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, state: GameState) -> int:
        empties = np.flatnonzero(state.legal_actions())
        return int(empties[self.rng.integers(empties.size)])
