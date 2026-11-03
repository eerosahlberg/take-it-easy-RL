"""Geometry invariants of the 19-cell board."""

from __future__ import annotations

import numpy as np
import pytest

from takeiteasy.board import (
    CELL_LINES,
    CELLS,
    LINE_CELL_MATRIX,
    LINE_CELLS,
    LINE_LENGTHS,
    LINES,
    N_CELLS,
    N_DIRECTIONS,
    N_LINES,
    NEIGHBORS,
    RADIUS,
)


def test_cell_count_and_radius():
    assert N_CELLS == 19
    assert len(CELLS) == 19
    assert len(set(CELLS)) == 19
    for q, r in CELLS:
        assert max(abs(q), abs(r), abs(q + r)) <= RADIUS


def test_all_hex_cells_present():
    expected = {
        (q, r)
        for q in range(-RADIUS, RADIUS + 1)
        for r in range(-RADIUS, RADIUS + 1)
        if abs(q + r) <= RADIUS
    }
    assert set(CELLS) == expected


def test_line_structure():
    assert N_DIRECTIONS == 3
    assert N_LINES == 15
    assert len(LINES) == 3
    assert all(len(per_direction) == 5 for per_direction in LINES)
    assert all(lengths == (3, 4, 5, 4, 3) for lengths in LINE_LENGTHS)


def test_every_cell_lies_on_exactly_three_lines():
    counts = LINE_CELL_MATRIX.sum(axis=0)
    assert np.all(counts == 3)


def test_each_cell_has_one_line_per_direction():
    for cell in range(N_CELLS):
        for direction in range(N_DIRECTIONS):
            line_id = direction * 5 + int(CELL_LINES[cell][direction])
            assert cell in LINE_CELLS[line_id]
            # The recorded line number must agree with which line holds the cell.
            matching = [
                line - direction * 5
                for line in range(direction * 5, direction * 5 + 5)
                if cell in LINE_CELLS[line]
            ]
            assert matching == [int(CELL_LINES[cell][direction])]


def test_lines_partition_cells_per_direction():
    for direction in range(N_DIRECTIONS):
        seen: list[int] = []
        for line in LINES[direction]:
            assert len(set(line)) == len(line)
            seen.extend(line)
        assert sorted(seen) == list(range(N_CELLS))


def test_lines_are_straight_and_contiguous():
    """Cells of a line are pairwise adjacent along one axis."""

    def step(direction: int) -> tuple[int, int]:
        return {0: (0, 1), 1: (1, -1), 2: (1, 0)}[direction]

    for direction, per_direction in enumerate(LINES):
        dq, dr = step(direction)
        for line in per_direction:
            coords = [CELLS[c] for c in line]
            coords.sort(key=lambda cr: cr[0] * dq + cr[1] * dr)
            for (q0, r0), (q1, r1) in zip(coords, coords[1:], strict=False):
                assert (q1 - q0, r1 - r0) == (dq, dr)


def test_adjacency_is_symmetric():
    assert len(NEIGHBORS) == N_CELLS
    for cell, nbrs in enumerate(NEIGHBORS):
        for nbr in nbrs:
            assert cell in NEIGHBORS[nbr]
            dq = CELLS[nbr][0] - CELLS[cell][0]
            dr = CELLS[nbr][1] - CELLS[cell][1]
            assert abs(dq) <= 1 and abs(dr) <= 1 and abs(dq + dr) <= 1


def test_neighbour_count_per_ring():
    counts = sorted(len(nbrs) for nbrs in NEIGHBORS)
    # 6 corners have 3 neighbours, 6 edges have 4, the centre has 6.
    assert counts == [3] * 6 + [4] * 6 + [6] + [6] * 6
    assert len(NEIGHBORS[0]) in (3, 4)


def test_line_matrix_shape():
    assert LINE_CELL_MATRIX.shape == (N_LINES, N_CELLS)
    # 15 lines x 19 cells per direction = 3 memberships per cell.
    assert LINE_CELL_MATRIX.sum() == 3 * N_CELLS == 57


def test_corner_cells():
    corners = {(2, 0), (-2, 2), (-2, 0), (2, -2), (0, 2), (0, -2)}
    corner_indices = [i for i, cell in enumerate(CELLS) if cell in corners]
    assert len(corner_indices) == 6
    for index in corner_indices:
        assert len(NEIGHBORS[index]) == 3


@pytest.mark.parametrize("cell", range(N_CELLS))
def test_cell_line_length_matches(cell):
    for direction in range(N_DIRECTIONS):
        line_id = direction * 5 + int(CELL_LINES[cell][direction])
        assert len(LINE_CELLS[line_id]) == LINE_LENGTHS[direction][int(CELL_LINES[cell][direction])]
