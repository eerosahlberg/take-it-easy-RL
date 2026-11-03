"""Greedy one-ply agent: maximise the immediate change in optimistic score.

The optimistic score counts each still-viable line at its best remaining value,
so maximising its delta naturally (a) keeps the valuable central lines whole and
(b) postpones breaking a line as long as possible.  Ties are broken by a fixed
priority that prefers long, high-value lines -- the centre of the board.
"""

from __future__ import annotations

import numpy as np

from ..board import EMPTY, LINE_CELLS, N_CELLS
from ..game import GameState
from ..scoring import partial_score
from ..tiles import TILE_ARRAY

__all__ = ["GreedyAgent", "placement_scores"]


def _line_priority() -> np.ndarray:
    """Per-cell prior: sum over crossing lines of length x best value."""
    priority = np.zeros(N_CELLS, dtype=np.float64)
    for line, cells in enumerate(LINE_CELLS):
        direction = line // 5
        best = int(TILE_ARRAY[:, direction].max())
        priority[list(cells)] += len(cells) * best
    return priority


_PRIORITY = _line_priority()


def placement_scores(cells: np.ndarray, tile: int) -> np.ndarray:
    """Score every empty cell for placing ``tile``; filled cells get ``-inf``."""
    cells = np.asarray(cells, dtype=np.int64)
    baseline = partial_score(cells)
    scores = np.full(N_CELLS, -np.inf)
    for cell in np.flatnonzero(cells == EMPTY):
        trial = cells.copy()
        trial[cell] = tile
        scores[cell] = partial_score(trial) - baseline
    return scores


class GreedyAgent:
    """Chooses the placement with the best immediate optimistic-score gain."""

    name = "greedy"

    def __init__(self, tie_break_noise: float = 0.0, seed: int | None = None):
        self.tie_break_noise = tie_break_noise
        self.rng = np.random.default_rng(seed)

    def act(self, state: GameState) -> int:
        assert state.current is not None
        scores = placement_scores(state.cells, state.current)
        tie_break = _PRIORITY.copy()
        if self.tie_break_noise:
            tie_break = tie_break + self.rng.normal(0.0, self.tie_break_noise, N_CELLS)
        combined = np.where(np.isfinite(scores), scores * 1000.0 + tie_break, -np.inf)
        return int(np.argmax(combined))
