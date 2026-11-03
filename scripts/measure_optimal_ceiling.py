"""Offline-optimal ceiling: best score with perfect foresight of each tile set.

For a fixed set of 19 drawn tiles, this computes the **maximum** score achievable
by assigning the 19 tiles to the 19 cells (a bijection), i.e. the value of a
clairvoyant player who knows the whole draw order in advance.  It bounds every
adaptive policy from above, so it answers the question "is a target score even
reachable?".

The model is the same one used in ``tests/test_max_score.py`` (per-line uniform
value flags) restricted to the 19 tiles that actually appear.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from takeiteasy.board import LINE_CELLS, N_CELLS, N_LINES
from takeiteasy.game import random_draw_sequence
from takeiteasy.tiles import TILE_ARRAY, VALUE_SETS

__all__ = ["optimal_offline_score"]

LINE_DIRECTION = tuple(line // 5 for line in range(N_LINES))


def optimal_offline_score(tiles, time_limit: float = 30.0, workers: int = 8) -> int:
    """Maximum score assignable to ``tiles`` (19 distinct tile indices).

    ``u[line, value] = 1`` means the line is uniformly ``value``, which requires
    every cell on the line to carry a tile with that stripe value.  ``u = 0``
    imposes nothing (the table allows any tile), so a broken line simply scores
    zero.  At most one value per line can be uniform.
    """
    from ortools.sat.python import cp_model

    tiles = list(tiles)
    all_indices = list(range(len(tiles)))
    model = cp_model.CpModel()
    tile_var = [model.NewIntVar(0, len(tiles) - 1, f"t{c}") for c in range(N_CELLS)]
    model.AddAllDifferent(tile_var)

    terms = []
    for line in range(N_LINES):
        direction = LINE_DIRECTION[line]
        length = len(LINE_CELLS[line])
        cells = LINE_CELLS[line]
        flags = []
        line_score = model.NewIntVar(
            0, length * max(VALUE_SETS[direction]), f"s{line}"
        )
        for value in VALUE_SETS[direction]:
            matching = [
                k for k, t in enumerate(tiles) if TILE_ARRAY[t, direction] == value
            ]
            flag = model.NewBoolVar(f"line{line}_val{value}")
            for cell in cells:
                # flag=1 => this cell's tile matches; flag=0 => unconstrained.
                model.AddAllowedAssignments(
                    [tile_var[cell], flag],
                    [(k, 1) for k in matching] + [(k, 0) for k in all_indices],
                )
            flags.append((flag, length * value))
        model.AddAtMostOne([flag for flag, _ in flags])
        # line_score is the value of the (unique) uniform value, else zero.
        model.Add(line_score == sum(flag * score for flag, score in flags))
        terms.append(line_score)

    model.Maximize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT failed with status {status}")
    return int(round(solver.ObjectiveValue()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit", type=float, default=20.0)
    args = parser.parse_args()

    scores = []
    start = time.perf_counter()
    for i in range(args.sets):
        tiles = random_draw_sequence(seed=args.seed + i)
        scores.append(optimal_offline_score(tiles, time_limit=args.time_limit))
    scores_arr = np.array(scores)
    print(
        f"offline-optimal (perfect foresight) over {args.sets} tile sets: "
        f"mean {scores_arr.mean():.1f}  min {scores_arr.min()}  "
        f"max {scores_arr.max()}  p10 {np.percentile(scores_arr, 10):.0f}  "
        f"({time.perf_counter() - start:.0f}s)"
    )


if __name__ == "__main__":
    main()
