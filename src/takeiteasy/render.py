"""ASCII rendering helpers for debugging and the command-line interface.

Layout: a cell at axial ``(q, r)`` is printed on text row ``2*r + q + 2*RADIUS``
and column ``_FIELD * (q + RADIUS)``.  Rows therefore alternate between three
and four cells, which reproduces the brick-like stagger of the physical flat-top
board.  Each cell shows three digits ordered like the tile's stripes:
``upper-left  vertical  lower-left``.
"""

from __future__ import annotations

import numpy as np

from .board import CELL_Q, CELL_R, EMPTY, LINE_CELLS, N_CELLS, N_DIRECTIONS, N_LINES, RADIUS
from .scoring import LINE_VALUES, feasible_masks, line_scores
from .tiles import TILE_ARRAY

__all__ = [
    "render_board",
    "render_lines",
    "render_score_breakdown",
    "direction_name",
    "cell_text",
]

_COLOR = "\033[1;36m"
_RESET = "\033[0m"

_FIELD = 6
_TEXT_ROWS = 4 * RADIUS + 1  # 9 staggered half-rows
_TEXT_COLS = _FIELD * (2 * RADIUS + 1)

_DIRECTION_NAMES = ("vertical", "lower-left->upper-right", "upper-left->lower-right")


def direction_name(direction: int) -> str:
    return _DIRECTION_NAMES[direction]


def cell_text(tile: int) -> str:
    """Three-character label ``upper-left vertical lower-left`` of a tile."""
    if tile == EMPTY:
        return " \u00b7 "
    vertical, lower_left, upper_left = TILE_ARRAY[tile]
    return f"{upper_left} {vertical} {lower_left}"


def _text_position(cell: int) -> tuple[int, int]:
    row = int(2 * CELL_R[cell] + CELL_Q[cell] + 2 * RADIUS)
    col = int(_FIELD * (CELL_Q[cell] + RADIUS))
    return row, col


def render_board(cells: np.ndarray, current: int | None = None, color: bool = True) -> str:
    """Render a board (complete or partial) as ASCII art."""
    cells = np.asarray(cells, dtype=np.int64)
    grid = [[" "] * _TEXT_COLS for _ in range(_TEXT_ROWS)]
    for cell in range(N_CELLS):
        row, col = _text_position(cell)
        text = cell_text(int(cells[cell]))
        if color and current is not None and cells[cell] == current:
            text = _COLOR + text + _RESET
        for offset, ch in enumerate(text):
            grid[row][col + offset] = ch
    body = "\n".join("".join(line).rstrip() for line in grid)
    if current is None:
        header = "no tile in hand"
    else:
        vertical, lower_left, upper_left = TILE_ARRAY[current]
        header = f"tile in hand: {vertical}-{lower_left}-{upper_left} (vertical-lowerLL-upperLL)"
    return f"{header}\n\n{body}"


def render_lines(cells: np.ndarray) -> str:
    """Per-line scores of a complete board, grouped by direction."""
    scores = line_scores(feasible_masks(cells))
    rows = []
    for direction in range(N_DIRECTIONS):
        parts = [f"{scores[direction * 5 + i]:>3}" for i in range(5)]
        rows.append(f"{direction_name(direction):<24} " + " ".join(parts))
    return "\n".join(rows)


def render_score_breakdown(cells: np.ndarray) -> str:
    """Human-readable score report for a finished board."""
    masks = feasible_masks(cells)
    scores = line_scores(masks)
    out = []
    for line_id in range(N_LINES):
        direction = line_id // 5
        if not scores[line_id]:
            continue
        k = int(masks[line_id]).bit_length() - 1
        value = int(LINE_VALUES[direction, k])
        length = len(LINE_CELLS[line_id])
        out.append(
            f"  {direction_name(direction):<24} line {line_id % 5}  "
            f"{length} x {value} = {scores[line_id]:>3}"
        )
    total = int(scores.sum())
    broken = int(np.sum(masks == 0))
    out.append(f"  {'TOTAL':<24} {'':<15} {total:>6}   ({broken} broken line(s))")
    return "\n".join(out)
