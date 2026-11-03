"""Verification that the maximum possible score is 307 (16 configurations).

Two independent methods are used so that a bug in :mod:`takeiteasy.scoring`
cannot validate itself.

**Method 1 -- line-value enumeration (always runs).**
Any board that scores on all 15 lines is uniquely described by the stripe value
chosen for each line: 3 choices x 15 lines.  Those 15 choices are not
independent, because the three values crossing a cell must be realisable by a
*single* tile and all 19 tiles must be distinct.  Enumerating the 3x3x3
per-direction line assignments (27 x 27 x 27 combinations, which is why the
score decomposes per direction) and keeping only tile-consistent boards
produces an exact maximum.

**Method 2 -- CP-SAT assignment model (skipped if OR-Tools is absent).**
19 cells x 27 tiles with an all-different constraint, maximising the summed
line scores.  A completely different formulation of the same question.
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
import pytest

from takeiteasy.board import LINE_CELLS, LINE_LENGTHS, N_CELLS, N_LINES
from takeiteasy.scoring import score_lines
from takeiteasy.tiles import N_TILES, TILE_ARRAY, VALUE_SETS

MAX_SCORE = 307
N_OPTIMAL_CONFIGURATIONS = 16
LINE_DIRECTION = tuple(line // 5 for line in range(N_LINES))


# ---------------------------------------------------------------------------
# helpers shared by the tests
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _line_index_of_cell_direction() -> tuple[tuple[int, int], ...]:
    """``_line_index_of_cell_direction()[cell * 3 + direction]`` -> (line, index)."""
    out = []
    for cell in range(N_CELLS):
        for direction in range(3):
            line = next(
                line
                for line in range(direction * 5, direction * 5 + 5)
                if cell in LINE_CELLS[line]
            )
            out.append((line, line % 5))
    return tuple(out)


def direction_assignment_scores(direction: int) -> dict[tuple[int, ...], int]:
    """Score of a direction for every assignment of values to its five lines."""
    lengths = LINE_LENGTHS[direction]
    table = {}
    for assignment in itertools.product(range(3), repeat=5):
        table[assignment] = sum(
            lengths[i] * VALUE_SETS[direction][assignment[i]] for i in range(5)
        )
    return table


def tile_from_values(values: tuple[int, int, int]) -> int:
    """Tile index with those stripe values (one exists for every legal triple)."""
    return next(i for i in range(N_TILES) if TILE_ARRAY[i].tolist() == list(values))


def board_from_assignments(assignments: list[tuple[int, ...]]) -> np.ndarray | None:
    """Realise per-line value choices as 19 distinct tiles, else ``None``.

    The three stripe values crossing a cell determine its tile uniquely, so the
    only freedom is which 19 tiles get used.  Returns ``None`` when duplicates
    would be required (tiles cannot be reused).
    """
    positions = _line_index_of_cell_direction()
    cells = np.empty(N_CELLS, dtype=np.int64)
    for cell in range(N_CELLS):
        values = []
        for direction in range(3):
            _, index = positions[cell * 3 + direction]
            values.append(VALUE_SETS[direction][assignments[direction][index]])
        cells[cell] = tile_from_values(tuple(values))
    if len(set(cells.tolist())) != N_CELLS:
        return None
    return cells


def assignment_score(assignments: list[tuple[int, ...]]) -> int:
    return sum(
        sum(
            LINE_LENGTHS[d][i] * VALUE_SETS[d][assignments[d][i]] for i in range(5)
        )
        for d in range(3)
    )


def enumerate_all_score_boards() -> tuple[int, set]:
    """Exhaustively find the best tile-consistent all-lines-scoring board.

    Returns ``(best_score, set_of_board_tuples)``.

    The search is exact: the score of a full-scoring board decomposes into one
    independent term per direction, so we enumerate the three per-direction
    assignments (``243^3`` triples) but prune aggressively -- a branch is only
    explored while ``score_so_far + best_possible_remaining >= best_found``.
    The innermost direction is evaluated with a vectorised bound test, which
    keeps the exhaustive scan fast.
    """
    tables = [direction_assignment_scores(d) for d in range(3)]
    assignments = [np.array(list(tables[d].keys()), dtype=np.int64) for d in range(3)]
    scores = [np.array(list(tables[d].values()), dtype=np.int64) for d in range(3)]
    order = [np.argsort(-scores[d], kind="stable") for d in range(3)]
    best_possible = [int(scores[d].max()) for d in range(3)]

    positions = _line_index_of_cell_direction()
    pos = np.array([[positions[cell * 3 + d][1] for d in range(3)] for cell in range(N_CELLS)])

    best = -1
    boards: set[tuple[int, ...]] = set()
    for ia in order[0]:
        a = assignments[0][ia]
        s0 = int(scores[0][ia])
        if s0 + best_possible[1] + best_possible[2] < best:
            break
        for ib in order[1]:
            b = assignments[1][ib]
            s1 = s0 + int(scores[1][ib])
            if s1 + best_possible[2] < best:
                break
            totals = s1 + scores[2]
            for ic in np.flatnonzero(totals >= max(best, 0)):
                c = assignments[2][ic]
                tile_ids = a[pos[:, 0]] * 9 + b[pos[:, 1]] * 3 + c[pos[:, 2]]
                if len(set(tile_ids.tolist())) != N_CELLS:
                    continue
                total = int(totals[ic])
                if total > best:
                    best = total
                    boards = {tuple(tile_ids.tolist())}
                elif total == best:
                    boards.add(tuple(tile_ids.tolist()))
    return best, boards


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_each_direction_contributes_19_cell_values():
    """The three line lengths of a direction always sum to 19 cells."""
    for direction in range(3):
        assert sum(LINE_LENGTHS[direction]) == 19


def test_direction_maxima():
    """Best per-direction line assignments -- verified by hand from the rules."""
    maxima = [max(direction_assignment_scores(d).values()) for d in range(3)]
    # 19 cells x highest value of each stripe family.
    assert maxima == [19 * 9, 19 * 7, 19 * 8]
    assert maxima == [171, 133, 152]


def test_relaxed_sum_of_direction_maxima():
    """Ignoring tile distinctness gives 456, so 307 is a genuine constraint."""
    assert sum(max(direction_assignment_scores(d).values()) for d in range(3)) == 456


def test_tile_availability_upper_bound():
    """No board beats the sum of the 19 most valuable tiles."""
    # A tile's total value = sum of its three stripes; all three count when
    # every line scores.
    totals = sorted((int(TILE_ARRAY[i].sum()) for i in range(N_TILES)), reverse=True)
    assert sum(totals[:N_CELLS]) == 328
    assert 328 >= MAX_SCORE


def test_enumeration_finds_307_and_sixteen_configurations():
    """The exact maximum over tile-consistent all-lines-scoring boards."""
    best, boards = enumerate_all_score_boards()
    assert best == MAX_SCORE
    assert len(boards) == N_OPTIMAL_CONFIGURATIONS
    # Every one of them really scores 307 through the production scorer, and
    # every one uses 19 distinct tiles.
    for board in boards:
        assert int(score_lines(np.array(board)).sum()) == MAX_SCORE
        assert len(set(board)) == N_CELLS


def test_optimal_boards_score_every_line():
    """A 307 board must score on all 15 lines -- no line can afford to break."""
    _, boards = enumerate_all_score_boards()
    for board in boards:
        assert np.all(score_lines(np.array(board)) > 0)


def test_no_board_can_score_more_than_maximum():
    """Random complete boards sampled from the full tile set never exceed 307."""
    rng = np.random.default_rng(2024)
    for _ in range(2000):
        cells = rng.permutation(N_TILES)[:N_CELLS]
        assert int(score_lines(cells).sum()) <= MAX_SCORE


def test_cpsat_direction_maxima():
    """CP-SAT on a simplified per-direction relaxation reaches the same maxima."""
    pytest.importorskip("ortools.sat.python.cp_model")
    from ortools.sat.python import cp_model
    for direction in range(3):
        model = cp_model.CpModel()
        # x[line][k] = 1 when line `line` uses candidate value k.
        x = [[model.NewBoolVar(f"x{line},{k}") for k in range(3)] for line in range(5)]
        for row_vars in x:
            model.AddExactlyOne(row_vars)
        terms = []
        for line in range(5):
            for k in range(3):
                terms.append(
                    LINE_LENGTHS[direction][line]
                    * VALUE_SETS[direction][k]
                    * x[line][k]
                )
        model.Maximize(sum(terms))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 30.0
        status = solver.Solve(model)
        assert status == cp_model.OPTIMAL
        assert int(round(solver.ObjectiveValue())) == sum(LINE_LENGTHS[direction]) * max(
            VALUE_SETS[direction]
        )


def test_cpsat_full_board_maximum():
    """CP-SAT assignment model: best full board is exactly 307."""
    pytest.importorskip("ortools.sat.python.cp_model")
    from ortools.sat.python import cp_model
    model = cp_model.CpModel()

    # cell_tile[c] = tile index on cell c; tiles cannot repeat.
    cell_tile = [model.NewIntVar(0, N_TILES - 1, f"t{c}") for c in range(N_CELLS)]
    model.AddAllDifferent(cell_tile)

    # For each line and candidate value: all its cells carry that value.
    line_value_var: list[list] = []
    terms = []
    for line in range(N_LINES):
        direction = LINE_DIRECTION[line]
        length = len(LINE_CELLS[line])
        cells = LINE_CELLS[line]
        flags = []
        for value in VALUE_SETS[direction]:
            matching = [t for t in range(N_TILES) if TILE_ARRAY[t, direction] == value]
            nonmatching = [
                t for t in range(N_TILES) if TILE_ARRAY[t, direction] != value
            ]
            flag = model.NewBoolVar(f"line{line}_val{value}")
            for cell in cells:
                # flag=1 => tile has this value; flag=0 => it does not.
                model.AddAllowedAssignments(
                    [cell_tile[cell], flag],
                    [(t, 1) for t in matching] + [(t, 0) for t in nonmatching],
                )
            flags.append(flag)
        # At most one value may be uniform across the line.
        model.AddAtMostOne(flags)
        line_score = model.NewIntVar(0, length * max(VALUE_SETS[direction]), f"s{line}")
        for k, value in enumerate(VALUE_SETS[direction]):
            model.Add(line_score == length * value).OnlyEnforceIf(flags[k])
        # When no value is uniform the line scores nothing.
        none_uniform = model.NewBoolVar(f"none{line}")
        model.AddBoolAnd([f.Not() for f in flags]).OnlyEnforceIf(none_uniform)
        model.AddBoolOr(list(flags)).OnlyEnforceIf(none_uniform.Not())
        model.Add(line_score == 0).OnlyEnforceIf(none_uniform)
        line_value_var.append(flags)
        terms.append(line_score)

    model.Maximize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 120.0
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)
    assert status == cp_model.OPTIMAL
    assert int(round(solver.ObjectiveValue())) == MAX_SCORE

    # The model's own solution must reproduce 307 in the production scorer.
    cells = np.array([solver.Value(t) for t in cell_tile], dtype=np.int64)
    assert len(set(cells.tolist())) == N_CELLS
    assert int(score_lines(cells).sum()) == MAX_SCORE
