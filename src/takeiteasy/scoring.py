"""Scoring for *Take It Easy*.

A line (one of the 15 edge-to-edge rows in the three directions) scores
``length * value`` if **every** cell on it shows the same stripe value in that
direction; if even one tile breaks the stripe the line scores nothing.

Each direction has exactly three possible stripe values, so the state of a line
is captured by a 3-bit feasibility mask: bit ``k`` is set while value
``VALUE_SETS[direction][k]`` is still compatible with every tile placed on the
line.  A full board therefore has either one bit set (the line scores) or none.

Because the total score is the sum of 15 independent line scores, it can be
rewritten as a sum over cells; :func:`cell_contributions` exposes that view and
:func:`partial_score` returns an optimistic bound used by the search baselines.
"""

from __future__ import annotations

import numpy as np

from .board import EMPTY, LINE_CELLS, N_CELLS, N_DIRECTIONS, N_LINES
from .tiles import N_VALUE_SETS, TILE_ARRAY, VALUE_SETS

__all__ = [
    "LINE_VALUES",
    "FULL_MASK",
    "feasible_masks",
    "line_scores",
    "score_board",
    "score_lines",
    "cell_contributions",
    "partial_score",
    "upper_bound",
    "ScoreTracker",
]

#: ``LINE_VALUES[d, k]`` -> k-th candidate stripe value for direction ``d``.
LINE_VALUES = np.array(VALUE_SETS, dtype=np.int64)

#: Mask with all ``N_VALUE_SETS`` bits set: every value still possible.
FULL_MASK = (1 << N_VALUE_SETS) - 1

#: ``LINE_DIRECTION[l]`` expanded once for vectorised use.
_LINE_DIR = np.repeat(np.arange(N_DIRECTIONS), N_LINES // N_DIRECTIONS)

#: ``_BIT_WEIGHT[l, k]`` -> bit value of candidate ``k`` on line ``l``.
_BIT_WEIGHT = (1 << np.arange(N_VALUE_SETS)).astype(np.int64)[None, :].repeat(N_LINES, axis=0)


def feasible_masks(cells: np.ndarray) -> np.ndarray:
    """3-bit feasibility mask of every line for a (possibly partial) board.

    ``cells`` is an ``int64`` array of shape ``(19,)`` holding tile indices or
    :data:`~takeiteasy.board.EMPTY`.
    """
    cells = np.asarray(cells, dtype=np.int64)
    masks = np.full(N_LINES, FULL_MASK, dtype=np.int64)
    for line_id, line_cells in enumerate(LINE_CELLS):
        tiles = cells[list(line_cells)]
        tiles = tiles[tiles != EMPTY]
        if tiles.size == 0:
            continue
        direction = _LINE_DIR[line_id]
        values = TILE_ARRAY[tiles, direction]
        mask = 0
        for k in range(N_VALUE_SETS):
            if np.all(values == LINE_VALUES[direction, k]):
                mask |= 1 << k
        masks[line_id] = mask
    return masks


def line_scores(masks: np.ndarray, complete: np.ndarray | None = None) -> np.ndarray:
    """Score of each of the 15 lines given feasibility masks.

    ``complete`` is an optional boolean array of length 15 marking lines whose
    every cell is filled.  Lines that are not complete score zero -- a line only
    counts when a stripe runs from one edge of the board to the other.
    """
    masks = np.asarray(masks, dtype=np.int64)
    out = np.zeros(N_LINES, dtype=np.int64)
    for line_id in range(N_LINES):
        if complete is not None and not bool(complete[line_id]):
            continue
        mask = int(masks[line_id])
        if mask == 0 or mask & (mask - 1):  # broken, or not yet decided
            continue
        k = mask.bit_length() - 1
        direction = _LINE_DIR[line_id]
        out[line_id] = len(LINE_CELLS[line_id]) * int(LINE_VALUES[direction, k])
    return out


def complete_lines(cells: np.ndarray) -> np.ndarray:
    """Boolean mask of lines whose every cell carries a tile."""
    cells = np.asarray(cells, dtype=np.int64)
    filled = cells != EMPTY
    return np.array(
        [bool(filled[list(line_cells)].all()) for line_cells in LINE_CELLS], dtype=bool
    )


def score_lines(cells: np.ndarray) -> np.ndarray:
    """Per-line scores of a (possibly partial) board, shape ``(15,)``.

    Only fully filled, stripe-uniform lines score.
    """
    cells = np.asarray(cells, dtype=np.int64)
    return line_scores(feasible_masks(cells), complete_lines(cells))


def score_board(cells: np.ndarray) -> tuple[int, np.ndarray]:
    """``(total, per-line scores)`` of a complete board."""
    per_line = score_lines(cells)
    return int(per_line.sum()), per_line


def cell_contributions(cells: np.ndarray) -> np.ndarray:
    """Score contribution of every cell (sums to the board score).

    Each cell lies on exactly three lines, so the total board score equals the
    sum of this array.  Useful for heat maps and debugging.
    """
    per_line = score_lines(cells)
    per_cell = np.zeros(N_CELLS, dtype=np.int64)
    for line_id, line_cells in enumerate(LINE_CELLS):
        score = int(per_line[line_id])
        if score:
            per_cell[list(line_cells)] += score // len(line_cells)
    return per_cell


def partial_score(cells: np.ndarray) -> int:
    """Optimistic score of a partial board.

    Lines that are still feasible count their best remaining value; broken
    lines count zero.  This equals the real score for a complete board and is
    an upper bound on any completion, which makes it a sound MCTS prior bound.
    """
    masks = feasible_masks(cells)
    total = 0
    for line_id in range(N_LINES):
        mask = int(masks[line_id])
        if mask == 0:
            continue
        direction = _LINE_DIR[line_id]
        best = max(int(LINE_VALUES[direction, k]) for k in range(N_VALUE_SETS) if mask >> k & 1)
        total += len(LINE_CELLS[line_id]) * best
    return total


def upper_bound(cells: np.ndarray) -> int:
    """Alias of :func:`partial_score` that spells out its meaning in searches."""
    return partial_score(cells)


def placement_delta(
    cells: np.ndarray, cell: int, tile: int, masks: np.ndarray | None = None
) -> int:
    """Change in the optimistic score caused by putting ``tile`` on ``cell``.

    This is the one-ply signal used by the greedy baseline: it rewards both
    keeping valuable lines alive and breaking them as late as possible.
    """
    before = partial_score(cells) if masks is None else _optimistic_from_masks(masks)
    trial = cells.copy()
    trial[cell] = tile
    return partial_score(trial) - before


def _optimistic_from_masks(masks: np.ndarray) -> int:
    total = 0
    for line_id in range(N_LINES):
        mask = int(masks[line_id])
        if mask == 0:
            continue
        direction = _LINE_DIR[line_id]
        best = max(int(LINE_VALUES[direction, k]) for k in range(N_VALUE_SETS) if mask >> k & 1)
        total += len(LINE_CELLS[line_id]) * best
    return total


class ScoreTracker:
    """Incremental per-line feasibility masks for building a board cell by cell.

    Kept as a small mutable helper because self-play touches the same state
    millions of times; recomputing 15 masks from scratch is wasteful.
    """

    __slots__ = ("filled", "masks", "remaining")

    def __init__(self) -> None:
        self.masks = np.full(N_LINES, FULL_MASK, dtype=np.int64)
        self.filled = np.zeros(N_LINES, dtype=np.int64)
        self.remaining = N_CELLS

    def copy(self) -> ScoreTracker:
        other = ScoreTracker.__new__(ScoreTracker)
        other.masks = self.masks.copy()
        other.filled = self.filled.copy()
        other.remaining = self.remaining
        return other

    def place(self, cell: int, tile: int) -> None:
        for line_id, line_cells in enumerate(LINE_CELLS):
            if cell not in line_cells:
                continue
            self.filled[line_id] += 1
            direction = _LINE_DIR[line_id]
            value = int(TILE_ARRAY[tile, direction])
            mask = int(self.masks[line_id])
            new_mask = 0
            for k in range(N_VALUE_SETS):
                if mask >> k & 1 and int(LINE_VALUES[direction, k]) == value:
                    new_mask |= 1 << k
            self.masks[line_id] = new_mask
        self.remaining -= 1

    def complete(self) -> np.ndarray:
        return self.filled == np.array([len(c) for c in LINE_CELLS], dtype=np.int64)

    def total(self) -> int:
        return int(line_scores(self.masks, self.complete()).sum())

    def optimistic_total(self) -> int:
        total = 0
        for line_id in range(N_LINES):
            mask = int(self.masks[line_id])
            if mask == 0:
                continue
            direction = _LINE_DIR[line_id]
            best = max(
                int(LINE_VALUES[direction, k]) for k in range(N_VALUE_SETS) if mask >> k & 1
            )
            total += len(LINE_CELLS[line_id]) * best
        return total
