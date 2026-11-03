"""The exact endgame solvers, checked against brute force.

Bag accounting is the part that is easy to get wrong: with ``e`` empty cells and
one tile in hand, ``e - 1`` more tiles are drawn from a bag of ``e + 7`` tiles,
because a round uses only 19 of the 27 tiles.
"""

from __future__ import annotations

import functools
import itertools

import numpy as np
import pytest

from takeiteasy.baselines.exact_tail import (
    SLACK,
    bag_size,
    chance_value,
    clairvoyant_value,
    line_state,
    optimal_value,
)
from takeiteasy.board import EMPTY, N_CELLS
from takeiteasy.scoring import score_lines
from takeiteasy.tiles import N_TILES, N_TILES_PER_ROUND


def _state_from_sequence(sequence, empty_cells: int):
    cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
    filled = N_CELLS - empty_cells
    cells[:filled] = sequence[:filled]
    hand = int(sequence[filled])
    future = [int(t) for t in sequence[filled + 1 :]]
    used = set(int(t) for t in sequence[: N_TILES_PER_ROUND])
    never_drawn = [t for t in range(N_TILES) if t not in used and t != hand]
    bag = future + never_drawn
    return cells, bag, hand


def test_slack_and_bag_size():
    assert SLACK == N_TILES - N_TILES_PER_ROUND == 8
    # 19 empty cells and a tile in hand -> 18 draws from a 26 tile bag.
    assert bag_size(19) == 26
    assert bag_size(2) == 9


@pytest.mark.parametrize("empty_cells", [1, 2, 3, 4])
def test_clairvoyant_matches_brute_force(empty_cells):
    rng = np.random.default_rng(empty_cells)
    for _ in range(3):
        sequence = rng.permutation(N_TILES)[:N_TILES_PER_ROUND]
        cells, bag, hand = _state_from_sequence(sequence, empty_cells)
        empties = list(np.flatnonzero(cells == EMPTY))
        draws = empty_cells - 1
        best = -1
        # The hand tile may go on any empty cell, and the drawn tiles may go on
        # any of the remaining cells: enumerate both choices.
        for cells_choice in itertools.permutations(empties, empty_cells):
            for combo in itertools.permutations(bag, draws):
                board = cells.copy()
                board[cells_choice[0]] = hand
                for cell, tile in zip(cells_choice[1:], combo, strict=True):
                    board[cell] = tile
                best = max(best, int(score_lines(board).sum()))
        assert clairvoyant_value(cells, bag, hand) == best


@pytest.mark.parametrize("empty_cells", [1, 2, 3])
def test_optimal_value_matches_brute_force(empty_cells):
    rng = np.random.default_rng(100 + empty_cells)
    for _ in range(3):
        sequence = rng.permutation(N_TILES)[:N_TILES_PER_ROUND]
        cells, bag, hand = _state_from_sequence(sequence, empty_cells)
        draws = tuple(sorted(int(t) for t in bag[: empty_cells - 1]))

        @functools.cache
        def value(board, pool, tile_in_hand):
            free = [i for i in range(N_CELLS) if board[i] == EMPTY]
            if not free:
                return int(score_lines(np.array(board)).sum())
            if not pool:
                return max(
                    int(
                        score_lines(
                            np.array([tile_in_hand if i == c else board[i] for i in range(N_CELLS)])
                        ).sum()
                    )
                    for c in free
                )
            total = 0.0
            for tile in pool:
                rest = tuple(t for t in pool if t != tile)
                best = -1
                for cell in free:
                    nxt = list(board)
                    nxt[cell] = tile_in_hand
                    best = max(best, value(tuple(nxt), rest, tile))
                total += best
            return total / len(pool)

        expected = value(tuple(int(c) for c in cells), draws, hand)
        assert optimal_value(cells, bag[: empty_cells - 1], hand) == pytest.approx(expected)


def test_chance_value_is_expectation_of_optimal_value():
    rng = np.random.default_rng(7)
    sequence = rng.permutation(N_TILES)[:N_TILES_PER_ROUND]
    cells, bag, hand = _state_from_sequence(sequence, 3)
    # A chance node takes the expectation over the *first* draw; each branch
    # then continues with that tile in hand and the remaining bag.
    manual = np.mean(
        [optimal_value(cells, tuple(t for t in bag if t != tile), int(tile)) for tile in bag]
    )
    assert chance_value(cells, bag) == pytest.approx(manual)


def test_clairvoyant_bounds_optimal():
    """Perfect foresight can never be worse than optimal play."""
    rng = np.random.default_rng(11)
    for _ in range(5):
        sequence = rng.permutation(N_TILES)[:N_TILES_PER_ROUND]
        cells, bag, hand = _state_from_sequence(sequence, 2)
        # With one draw left the bag is one tile; foresight must be at least as
        # good as playing optimally.
        assert clairvoyant_value(cells, bag, hand) >= optimal_value(
            cells, bag[:1], hand
        ) - 1e-9


def test_complete_board_short_circuits():
    rng = np.random.default_rng(3)
    board = rng.permutation(N_TILES)[:N_CELLS]
    expected = int(score_lines(board).sum())
    assert clairvoyant_value(board, (), 0) == expected
    assert optimal_value(board, (), 0) == pytest.approx(expected)


def test_line_state_semantics():
    board = np.full(N_CELLS, EMPTY, dtype=np.int64)
    state = line_state(board)
    assert np.all(state == 0)  # nothing placed
    board[:] = 0  # tile 0 carries the first value of each direction
    state = line_state(board)
    # Direction 0 uses 1, direction 1 uses 2, direction 2 uses 3.
    assert np.all(state[:5] == 1)
    assert np.all(state[5:10] == 2)
    assert np.all(state[10:] == 3)
    board[0] = 26  # a tile with different stripe values
    state = line_state(board)
    assert (state == -1).any()


def test_insufficient_bag_raises():
    board = np.full(N_CELLS, EMPTY, dtype=np.int64)
    with pytest.raises(ValueError):
        clairvoyant_value(board, [1, 2], 3)
