"""Depth-limited expectimax over the *known* remaining bag.

Because the bag composition is public, the expected value of a placement can be
estimated by averaging over the tiles that may still arrive.  With ``d`` plies
of lookahead and ``m`` remaining tiles the branching factor is ``19 * m`` per
ply, so this agent is exact only for very small ``m``; it is meant as a
mid-strength reference between greedy and MCTS.

At the leaves the static evaluator is the optimistic score, which is an
admissible bound on the final score and correlates well with it.
"""

from __future__ import annotations

import numpy as np

from ..board import EMPTY, N_CELLS
from ..game import GameState
from ..scoring import feasible_masks, partial_score
from ..tiles import TILE_ARRAY

__all__ = ["ExpectimaxAgent"]


def _leaf_value(cells: np.ndarray, masks: np.ndarray) -> float:
    """Optimistic score plus a small bonus for lines with several cells placed.

    Uniform lines that are already nearly complete are much more likely to
    stay intact, so they are worth slightly more than a pure upper bound
    suggests.
    """
    filled = cells != EMPTY
    bonus = 0.0
    from ..board import LINE_CELLS

    for line, line_cells in enumerate(LINE_CELLS):
        mask = int(masks[line])
        if mask == 0 or mask & (mask - 1):
            continue
        placed = int(filled[list(line_cells)].sum())
        if placed:
            direction = line // 5
            value = int(TILE_ARRAY[:, direction].max())
            bonus += 0.05 * placed * value
    return float(partial_score(cells)) + bonus


class ExpectimaxAgent:
    """Lookahead over a sampled or enumerated set of possible next tiles."""

    name = "expectimax"

    def __init__(
        self,
        depth: int = 2,
        sample_tiles: int = 6,
        seed: int | None = None,
    ):
        self.depth = depth
        self.sample_tiles = sample_tiles
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------- api
    def act(self, state: GameState) -> int:
        assert state.current is not None
        empties = np.flatnonzero(state.legal_actions())
        remaining = tuple(int(t) for t in np.flatnonzero(state.in_bag))
        values = np.full(N_CELLS, -np.inf)
        for cell in empties:
            cells = state.cells.copy()
            cells[cell] = state.current
            values[cell] = self._value(cells, remaining, self.depth)
        return int(np.argmax(values))

    # ------------------------------------------------------------ recursion
    def _value(self, cells: np.ndarray, remaining: tuple[int, ...], depth: int) -> float:
        empties = np.flatnonzero(cells == EMPTY)
        if depth <= 0 or len(remaining) == 0 or empties.size == 0:
            return _leaf_value(cells, feasible_masks(cells))
        # Expectation over the next tile, from the plane of full knowledge.
        if len(remaining) > self.sample_tiles:
            picks = self.rng.choice(remaining, size=self.sample_tiles, replace=False)
        else:
            picks = np.array(remaining)
        total = 0.0
        for tile in picks:
            tile = int(tile)
            rest = tuple(t for t in remaining if t != tile)
            best = -np.inf
            for cell in empties:
                trial = cells.copy()
                trial[cell] = tile
                best = max(best, self._value(trial, rest, depth - 1))
            total += best
        return total / len(picks)
