"""Exact endgame solvers for *Take It Easy*.

Bag accounting is the subtle part.  A round draws 19 of the 27 tiles, and one of
those 19 is the tile currently in hand.  With ``e`` empty cells remaining there
are therefore ``e - 1`` further draws, taken uniformly without replacement from
the bag of ``27 - 19 + (e - 1) = e + 7`` tiles.  So ::

    bag size == empty cells + 7

and **8 tiles of the round are never used at all**.  Consequently the endgame is
not a bijection between tiles and cells.

Two exact quantities are provided:

:func:`clairvoyant_value`
    Best score reachable using *any* subset of the bag in *any* order -- perfect
    foresight over future draws.  This bounds every policy's expectation and is
    the reference for regret measurement.

:func:`optimal_value`
    The true optimal-play expected score, by backward induction over the actual
    chance distribution.  Exact but exponential, so practical only for the last
    few moves.

Both take the partial board, the bag contents, and the tile currently in hand.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ..board import EMPTY, LINE_CELLS, N_CELLS, N_LINES
from ..scoring import score_lines
from ..tiles import N_TILES, N_TILES_PER_ROUND, TILE_ARRAY

__all__ = [
    "SLACK",
    "bag_size",
    "chance_value",
    "clairvoyant_value",
    "optimal_value",
    "exact_action_values",
    "best_completion",
    "line_state",
    "DEFAULT_CLAIRVOYANT_LIMIT",
    "DEFAULT_OPTIMAL_LIMIT",
]

#: Tiles that never enter play in a round: 27 - 19 placed = 8.
SLACK = N_TILES - N_TILES_PER_ROUND  # 8

DEFAULT_CLAIRVOYANT_LIMIT = 9
DEFAULT_OPTIMAL_LIMIT = 3

_LINE_LEN = np.array([len(cells) for cells in LINE_CELLS], dtype=np.int64)

#: ``LINE_OF_CELL[cell, direction]`` -> flat line id crossing that cell.
LINE_OF_CELL = np.zeros((N_CELLS, 3), dtype=np.int64)
for _line, _cells in enumerate(LINE_CELLS):
    for _cell in _cells:
        LINE_OF_CELL[_cell, _line // 5] = _line

#: ``TILE_VALUE_ON_LINE[tile, line]`` -> stripe value of that tile on that line.
TILE_VALUE_ON_LINE = np.stack(
    [TILE_ARRAY[:, line // 5] for line in range(N_LINES)], axis=1
).astype(np.int64)

#: Highest stripe value a line can ever take.
MAX_VALUE = np.array(
    [int(TILE_ARRAY[:, line // 5].max()) for line in range(N_LINES)], dtype=np.int64
)


def bag_size(empty_cells: int) -> int:
    """Bag size when ``empty_cells`` cells are free and one tile is in hand.

    ``empty_cells - 1`` tiles will still be drawn, drawn from a bag that starts
    with ``empty_cells - 1 + SLACK`` tiles.
    """
    return empty_cells - 1 + SLACK


def line_state(cells: np.ndarray) -> np.ndarray:
    """Per-line stripe value of a partial board.

    Positive: the value all placed tiles agree on.  Zero: nothing placed yet.
    Negative: broken, can never score.
    """
    cells = np.asarray(cells, dtype=np.int64)
    values = np.zeros(N_LINES, dtype=np.int64)
    for line, line_cells in enumerate(LINE_CELLS):
        direction = line // 5
        tiles = cells[list(line_cells)]
        tiles = tiles[tiles != EMPTY]
        if tiles.size == 0:
            continue
        stripe = TILE_ARRAY[tiles, direction]
        values[line] = int(stripe[0]) if np.all(stripe == stripe[0]) else -1
    return values


def _bound(state: np.ndarray) -> int:
    """Admissible bound: unbroken lines may reach the direction maximum."""
    return int((np.where(state >= 0, MAX_VALUE, 0) * _LINE_LEN).sum())


def _place(state: np.ndarray, cell: int, tile: int) -> np.ndarray:
    new_state = state.copy()
    lines = LINE_OF_CELL[cell]
    for direction in range(3):
        line = int(lines[direction])
        current = int(new_state[line])
        if current < 0:
            continue
        value = int(TILE_VALUE_ON_LINE[tile, line])
        if current == 0:
            new_state[line] = value
        elif current != value:
            new_state[line] = -1
    return new_state


def _state_score(state: np.ndarray) -> int:
    return int((np.where(state > 0, state, 0) * _LINE_LEN).sum())


def clairvoyant_value(cells: np.ndarray, bag, hand: int) -> int:
    """Best final score using perfect foresight over the bag.

    Places ``hand`` first, then fills every empty cell with the best choice from
    ``bag`` (which may be larger than the number of empty cells; unused tiles are
    simply ignored).  Upper bound on any policy's expected score here.
    """
    cells = np.asarray(cells, dtype=np.int64)
    empties = [int(c) for c in np.flatnonzero(cells == EMPTY)]
    if not empties:
        return int(score_lines(cells).sum())
    pool = [int(t) for t in bag]
    if len(pool) < len(empties) - 1:
        raise ValueError(f"{len(empties)} empty cells but only {len(pool)} tiles in the bag")
    pool_arr = np.array(pool, dtype=np.int64)
    line_len_list = _LINE_LEN.tolist()
    state0 = line_state(cells)
    hand = int(hand)
    best = [-1]

    def recurse(free: list[int], used: int, tile: int, state: np.ndarray) -> None:
        """Place ``tile`` on each remaining cell, then draw from ``pool``."""
        if _bound(state) <= best[0]:
            return
        if not free:
            total = 0
            for line in range(N_LINES):
                value = int(state[line])
                if value > 0:
                    total += value * line_len_list[line]
            if total > best[0]:
                best[0] = total
            return
        # ``tile`` is the tile currently in hand: choose its cell freely.
        for index, cell in enumerate(free):
            placed = _place(state, cell, tile)
            remaining_cells = free[:index] + free[index + 1 :]
            if not remaining_cells:
                recurse([], used, -1, placed)
                continue
            for slot in range(len(pool_arr)):
                if used >> slot & 1:
                    continue
                recurse(
                    remaining_cells,
                    used | (1 << slot),
                    int(pool_arr[slot]),
                    placed,
                )

    recurse(empties, 0, hand, state0)
    return best[0]


def optimal_value(cells: np.ndarray, bag, hand: int) -> float:
    """Exact optimal-play expected score with the tile ``hand`` in hand.

    Backward induction over the uniform draw-without-replacement distribution.
    Cost grows like ``(|bag| * empty_cells) ** empty_cells``; use only near the
    end of a round.
    """
    cells = np.asarray(cells, dtype=np.int64)
    empty_count = int((cells == EMPTY).sum())
    if empty_count == 0:
        return float(score_lines(cells).sum())
    pool = tuple(sorted(int(t) for t in bag))
    if len(pool) < empty_count - 1:
        raise ValueError(f"{empty_count} empty cells but only {len(pool)} tiles in the bag")
    board = tuple(int(c) for c in cells)
    state = tuple(int(v) for v in line_state(cells))
    line_len = tuple(int(x) for x in _LINE_LEN)
    line_of_cell = LINE_OF_CELL
    tile_line = TILE_VALUE_ON_LINE

    def place(state_tuple: tuple[int, ...], cell: int, tile: int) -> tuple[int, ...]:
        values = list(state_tuple)
        lines = line_of_cell[cell]
        for direction in range(3):
            line = int(lines[direction])
            current = values[line]
            if current < 0:
                continue
            value = int(tile_line[tile, line])
            if current == 0:
                values[line] = value
            elif current != value:
                values[line] = -1
        return tuple(values)

    def state_score(state_tuple: tuple[int, ...]) -> int:
        return sum(
            v * line_len[i] for i, v in enumerate(state_tuple) if v > 0
        )

    @cache
    def solve(
        board_key: tuple[int, ...],
        state_key: tuple[int, ...],
        pool_key: tuple[int, ...],
        hand_key: int,
    ) -> float:
        """Optimal expected score with ``hand_key`` in hand and ``pool_key`` in the bag."""
        free = [i for i, c in enumerate(board_key) if c == EMPTY]
        if not free:
            return float(state_score(state_key))
        if len(free) == 1:
            # Last cell: place the tile in hand, nothing else can arrive.
            return float(max(state_score(place(state_key, c, hand_key)) for c in free))

        total = 0.0
        for tile in pool_key:
            rest = tuple(t for t in pool_key if t != tile)
            best = -1.0
            for cell in free:
                board = list(board_key)
                board[cell] = hand_key
                value = solve(
                    tuple(board), place(state_key, cell, hand_key), rest, int(tile)
                )
                if value > best:
                    best = value
            total += best
        return total / len(pool_key)

    return solve(board, state, pool, int(hand))


def exact_action_values(cells: np.ndarray, bag, hand: int) -> np.ndarray:
    """Exact optimal expected score for every cell, with ``hand`` in hand.

    Entry ``c`` is the expected score when the in-hand tile is placed on cell
    ``c`` and play is thereafter optimal, averaging over the uniform draw of the
    next tile from ``bag`` (``bag`` must already exclude ``hand``).  Occupied
    cells are ``-inf``.  The largest finite entry equals
    ``optimal_value(cells, bag, hand)``.
    """
    cells = np.asarray(cells, dtype=np.int64)
    empties = np.flatnonzero(cells == EMPTY)
    values = np.full(N_CELLS, -np.inf, dtype=np.float64)
    if empties.size == 0:
        return values
    hand = int(hand)
    pool = tuple(int(t) for t in bag)
    if len(pool) < empties.size - 1:
        raise ValueError(f"{empties.size} empty cells but only {len(pool)} tiles in the bag")
    if len(pool) == 0:
        # No tile can follow: place the hand tile and score the board.
        for cell in empties:
            board = cells.copy()
            board[cell] = hand
            values[cell] = float(score_lines(board).sum())
        return values
    for cell in empties:
        trial = cells.copy()
        trial[cell] = hand
        total = 0.0
        for tile in pool:
            rest = tuple(t for t in pool if t != tile)
            total += optimal_value(trial, rest, int(tile))
        values[cell] = total / len(pool)
    return values


def chance_value(cells: np.ndarray, bag) -> float:
    """Exact expected score when the next tile is drawn uniformly from ``bag``.

    This is the value of a *chance node*: the board is fixed, ``bag`` holds every
    tile that may still be drawn, and no tile is in hand yet.  It equals the mean
    of :func:`optimal_value` over the possible draws.
    """
    pool = tuple(int(t) for t in bag)
    if not pool:
        return float(score_lines(np.asarray(cells, dtype=np.int64)).sum())
    total = 0.0
    for tile in pool:
        rest = tuple(t for t in pool if t != tile)
        total += optimal_value(cells, rest, tile)
    return total / len(pool)


def best_completion(cells: np.ndarray, bag, hand: int) -> np.ndarray:
    """Board attaining :func:`clairvoyant_value`."""
    target = clairvoyant_value(cells, bag, hand)
    cells = np.asarray(cells, dtype=np.int64)
    empties = [int(c) for c in np.flatnonzero(cells == EMPTY)]
    pool = [int(t) for t in bag]

    def search(position: int, board: np.ndarray, pool_left: list[int]) -> np.ndarray | None:
        if position == len(empties):
            return board.copy() if int(score_lines(board).sum()) == target else None
        cell = empties[position]
        if position == 0:
            board[cell] = int(hand)
            found = search(1, board, pool_left)
            board[cell] = EMPTY
            return found
        for index, tile in enumerate(pool_left):
            board[cell] = tile
            found = search(position + 1, board, pool_left[:index] + pool_left[index + 1 :])
            board[cell] = EMPTY
            if found is not None:
                return found
        return None

    solution = search(0, cells.copy(), pool)
    if solution is None:  # pragma: no cover - defensive
        raise RuntimeError("clairvoyant_value found a value with no realisation")
    return solution
