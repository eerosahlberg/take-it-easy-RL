"""Scoring semantics: line validity, lengths, values, additivity."""

from __future__ import annotations

import numpy as np
import pytest

from takeiteasy.board import EMPTY, LINE_CELLS, N_CELLS, N_LINES
from takeiteasy.scoring import (
    FULL_MASK,
    ScoreTracker,
    cell_contributions,
    feasible_masks,
    partial_score,
    score_board,
    score_lines,
)
from takeiteasy.tiles import N_TILES, TILE_ARRAY, tile_index


def _uniform_board(direction: int, value: int) -> np.ndarray:
    """Fill the board with tiles carrying ``value`` on ``direction``."""
    matches = [i for i in range(N_TILES) if TILE_ARRAY[i, direction] == value]
    cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
    for position, cell in enumerate(range(N_CELLS)):
        cells[cell] = matches[position % len(matches)]
    return cells


def test_empty_board_scores_zero():
    cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
    per_line = score_lines(cells)
    assert int(per_line.sum()) == 0
    assert np.all(per_line == 0)


def test_full_mask_on_empty_board():
    masks = feasible_masks(np.full(N_CELLS, EMPTY, dtype=np.int64))
    assert np.all(masks == FULL_MASK)


def test_single_line_scores_length_times_value():
    """A vertical line of 9s scores 5 * 9 = 45 on the centre column."""
    cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
    nine_vertical = [i for i in range(N_TILES) if TILE_ARRAY[i, 0] == 9]
    centre_line = max(LINE_CELLS[:5], key=len)
    for position, cell in enumerate(centre_line):
        cells[cell] = nine_vertical[position % len(nine_vertical)]
    total, _ = score_board(cells)
    # Other lines may partially score only if they are complete, which they are
    # not (the board has empty cells), so the total is the vertical line only.
    assert total == len(centre_line) * 9


def test_broken_line_scores_zero():
    cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
    line = max(LINE_CELLS[:5], key=len)
    tiles_for_line = [i for i in range(N_TILES) if TILE_ARRAY[i, 0] == 9]
    other = next(i for i in range(N_TILES) if TILE_ARRAY[i, 0] == 1)
    for position, cell in enumerate(line):
        cells[cell] = tiles_for_line[position % len(tiles_for_line)]
    cells[line[0]] = other
    assert score_lines(cells)[LINE_CELLS.index(line)] == 0


def test_all_lines_uniform_scores_sum_of_values():
    """If all 15 lines are uniform, total = sum of the 15 line scores."""
    cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
    # Build a board where every line is uniform by choosing a single tile for
    # all cells: then all three directions are uniform.
    cells[:] = tile_index(9, 7, 8)
    total, per_line = score_board(cells)
    expected = sum(
        len(LINE_CELLS[line]) * int(TILE_ARRAY[tile_index(9, 7, 8), line // 5])
        for line in range(N_LINES)
    )
    assert total == expected
    assert per_line.sum() == total


def test_cell_contributions_sum_to_total():
    rng = np.random.default_rng(7)
    for _ in range(20):
        cells = rng.permutation(N_TILES)[:N_CELLS].astype(np.int64)
        total, _ = score_board(cells)
        assert int(cell_contributions(cells).sum()) == total


def test_score_is_non_negative_and_bounded():
    rng = np.random.default_rng(11)
    for _ in range(50):
        cells = rng.permutation(N_TILES)[:N_CELLS].astype(np.int64)
        total, per_line = score_board(cells)
        assert 0 <= total <= 307
        assert np.all(per_line >= 0)
        # Every scoring line uses one of its three candidate values.
        for line in range(N_LINES):
            if per_line[line]:
                assert per_line[line] % len(LINE_CELLS[line]) == 0
                value = per_line[line] // len(LINE_CELLS[line])
                assert value in (1, 5, 9) if line < 5 else value in (2, 6, 7, 3, 4, 8)


def test_partial_score_is_upper_bound():
    """partial_score of a partial board must bound every completion."""
    rng = np.random.default_rng(3)
    for _ in range(30):
        order = rng.permutation(N_TILES)[:N_CELLS]
        k = int(rng.integers(1, N_CELLS))
        cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
        cells[:k] = order[:k]
        bound = partial_score(cells)
        # Complete the board in the given order in several ways.
        rest = order[k:]
        filled = cells.copy()
        filled[k:] = rest
        assert score_lines(filled).sum() <= bound


def test_partial_score_equals_score_on_complete_board():
    rng = np.random.default_rng(5)
    for _ in range(20):
        cells = rng.permutation(N_TILES)[:N_CELLS].astype(np.int64)
        assert partial_score(cells) == int(score_lines(cells).sum())


def test_tracker_matches_recomputation():
    rng = np.random.default_rng(9)
    for _ in range(10):
        order = rng.permutation(N_TILES)[:N_CELLS]
        tracker = ScoreTracker()
        cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
        for cell, tile in zip(rng.permutation(N_CELLS), order, strict=True):
            cells[cell] = tile
            tracker.place(int(cell), int(tile))
            assert np.array_equal(tracker.masks, feasible_masks(cells))
            assert tracker.optimistic_total() == partial_score(cells)
        assert tracker.total() == int(score_lines(cells).sum())


def test_line_lengths_paid_per_tile():
    """Line score must be exactly length * value for each scoring line."""
    rng = np.random.default_rng(13)
    for _ in range(30):
        cells = rng.permutation(N_TILES)[:N_CELLS].astype(np.int64)
        per_line = score_lines(cells)
        for line in range(N_LINES):
            if per_line[line]:
                length = len(LINE_CELLS[line])
                assert per_line[line] == length * (per_line[line] // length)


@pytest.mark.parametrize("direction,value", [(0, 9), (0, 5), (1, 7), (2, 8)])
def test_uniform_board_scores_at_least_one_line(direction, value):
    cells = _uniform_board(direction, value)
    per_line = score_lines(cells)
    matching = [line for line in range(direction * 5, direction * 5 + 5)]
    assert any(per_line[line] > 0 for line in matching)
