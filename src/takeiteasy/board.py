"""Board geometry for *Take It Easy* (Peter Burley, 1983).

The board is a hexagon of side 3 made of 19 hexagonal cells.  Cells are
addressed with flat-top axial coordinates ``(q, r)`` with
``max(|q|, |r|, |q+r|) <= 2``.

There are three scoring-line directions and five lines in each direction::

    direction 0  VERTICAL            key = q              lengths 3,4,5,4,3
    direction 1  LOWER-LEFT -> UPPER-RIGHT  key = q + r    lengths 3,4,5,4,3
    direction 2  UPPER-LEFT -> LOWER-RIGHT  key = r        lengths 3,4,5,4,3

Direction 0 uses the middle stripe of a tile (values 1/5/9), direction 1 the
lower-left one (2/6/7) and direction 2 the upper-left one (3/4/8), because the
tiles have to be placed with their numbers upright.

Screen coordinates used by the ASCII renderer: ``x = q + 2`` (column 0..4) and
``y_half = 2*r + q`` (half-rows -4..4), i.e. neighbouring columns are offset by
half a cell, exactly like the physical flat-top board.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "EMPTY",
    "RADIUS",
    "N_CELLS",
    "N_LINES",
    "N_DIRECTIONS",
    "DIRECTION_VERTICAL",
    "DIRECTION_LOWER_LEFT",
    "DIRECTION_UPPER_LEFT",
    "CELLS",
    "CELL_INDEX",
    "CELL_Q",
    "CELL_R",
    "CELL_X",
    "CELL_Y_HALF",
    "LINES",
    "LINE_LENGTHS",
    "CELL_LINES",
    "LINE_CELL_MATRIX",
    "NEIGHBORS",
    "NEIGHBOR_TABLE",
    "index_of",
]

EMPTY = -1
RADIUS = 2
N_CELLS = 19
N_DIRECTIONS = 3
LINES_PER_DIRECTION = 5
N_LINES = N_DIRECTIONS * LINES_PER_DIRECTION

DIRECTION_VERTICAL = 0
DIRECTION_LOWER_LEFT = 1  # lower-left -> upper-right diagonal
DIRECTION_UPPER_LEFT = 2  # upper-left -> lower-right diagonal

#: Canonical cell order: by q, then by r.
CELLS: tuple[tuple[int, int], ...] = tuple(
    (q, r)
    for q in range(-RADIUS, RADIUS + 1)
    for r in range(-RADIUS, RADIUS + 1)
    if max(abs(q), abs(r), abs(q + r)) <= RADIUS
)
assert len(CELLS) == N_CELLS

CELL_INDEX: dict[tuple[int, int], int] = {cell: i for i, cell in enumerate(CELLS)}
CELL_Q = np.array([q for q, _ in CELLS], dtype=np.int64)
CELL_R = np.array([r for _, r in CELLS], dtype=np.int64)

#: ASCII column of each cell (0..4).
CELL_X = CELL_Q + RADIUS
#: ASCII half-row of each cell (-4..4); neighbouring columns differ by half a row.
CELL_Y_HALF = 2 * CELL_R + CELL_Q


def _line_key(direction: int, q: int, r: int) -> int:
    """The line constant of cell ``(q, r)`` in ``direction``."""
    if direction == DIRECTION_VERTICAL:
        return q
    if direction == DIRECTION_LOWER_LEFT:
        return q + r
    return r


def _build_lines() -> tuple[tuple[tuple[int, ...], ...], ...]:
    lines: list[tuple[tuple[int, ...], ...]] = []
    for direction in range(N_DIRECTIONS):
        per_direction = []
        for key in range(-RADIUS, RADIUS + 1):
            cells = tuple(
                i for i, (q, r) in enumerate(CELLS) if _line_key(direction, q, r) == key
            )
            assert cells, (direction, key)
            per_direction.append(cells)
        lines.append(tuple(per_direction))
    return tuple(lines)


#: ``LINES[direction][line_number]`` -> tuple of cell indices.
LINES: tuple[tuple[tuple[int, ...], ...], ...] = _build_lines()

#: ``LINE_LENGTHS[direction][line_number]`` -> 3,4,5,4,3 for every direction.
LINE_LENGTHS: tuple[tuple[int, ...], ...] = tuple(
    tuple(len(line) for line in per_direction) for per_direction in LINES
)
assert all(lengths == (3, 4, 5, 4, 3) for lengths in LINE_LENGTHS)

#: Flattened view: line 0..14 with ``LINE_DIRECTION[i]`` and ``LINE_INDEX[i]``.
LINE_CELLS: tuple[tuple[int, ...], ...] = tuple(line for d in LINES for line in d)
LINE_DIRECTION = tuple(d for d in range(N_DIRECTIONS) for _ in LINES[d])
LINE_INDEX = tuple(i for d in range(N_DIRECTIONS) for i in range(LINES_PER_DIRECTION))

#: ``CELL_LINES[cell][direction]`` -> line number of that cell in that direction.
CELL_LINES = np.zeros((N_CELLS, N_DIRECTIONS), dtype=np.int64)
for _d in range(N_DIRECTIONS):
    for _l, _cells in enumerate(LINES[_d]):
        CELL_LINES[list(_cells), _d] = _l

#: Boolean (15, 19) matrix, ``LINE_CELL_MATRIX[l, c]`` is True if cell c is on line l.
LINE_CELL_MATRIX = np.zeros((N_LINES, N_CELLS), dtype=bool)
for _l, _cells in enumerate(LINE_CELLS):
    LINE_CELL_MATRIX[_l, list(_cells)] = True

#: Axial neighbour offsets of a flat-top hex grid.
_NEIGHBOR_OFFSETS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))
NEIGHBORS: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        CELL_INDEX[(q + dq, r + dr)]
        for dq, dr in _NEIGHBOR_OFFSETS
        if (q + dq, r + dr) in CELL_INDEX
    )
    for q, r in CELLS
)
NEIGHBOR_TABLE = np.full((N_CELLS, 6), EMPTY, dtype=np.int64)
for _c, _nbrs in enumerate(NEIGHBORS):
    NEIGHBOR_TABLE[_c, : len(_nbrs)] = _nbrs


def index_of(q: int, r: int) -> int:
    """Cell index of axial coordinates ``(q, r)``."""
    return CELL_INDEX[(q, r)]
