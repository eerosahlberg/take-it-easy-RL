"""The 27-tile set and its indexing."""

from __future__ import annotations

import numpy as np

from takeiteasy import tiles
from takeiteasy.tiles import (
    N_TILES,
    N_TILES_PER_ROUND,
    TILE_ARRAY,
    TILE_VALUES,
    VALUE_SETS,
    tile_index,
    tile_values,
    tiles_with_value,
)


def test_tile_count():
    assert N_TILES == 27
    assert N_TILES_PER_ROUND == 19
    assert len(TILE_VALUES) == 27
    assert len(set(TILE_VALUES)) == 27


def test_value_sets_are_disjoint_and_complete():
    assert VALUE_SETS == ((1, 5, 9), (2, 6, 7), (3, 4, 8))
    flat = [v for group in VALUE_SETS for v in group]
    assert sorted(flat) == list(range(1, 10))
    assert len(set(flat)) == 9


def test_every_combination_present_exactly_once():
    all_combos = {
        (a, b, c) for a in VALUE_SETS[0] for b in VALUE_SETS[1] for c in VALUE_SETS[2]
    }
    assert set(TILE_VALUES) == all_combos


def test_index_roundtrip():
    for index, values in enumerate(TILE_VALUES):
        assert tile_values(index) == values
        assert tile_index(*values) == index


def test_index_inverse_for_all_inputs():
    for vertical in VALUE_SETS[0]:
        for lower_left in VALUE_SETS[1]:
            for upper_left in VALUE_SETS[2]:
                index = tile_index(vertical, lower_left, upper_left)
                assert 0 <= index < N_TILES
                assert TILE_VALUES[index] == (vertical, lower_left, upper_left)


def test_value_distribution_per_direction():
    for direction, group in enumerate(VALUE_SETS):
        column = TILE_ARRAY[:, direction]
        for value in group:
            assert np.sum(column == value) == 9


def test_tiles_with_value():
    for direction, group in enumerate(VALUE_SETS):
        for value in group:
            indices = tiles_with_value(direction, value)
            assert len(indices) == 9
            for index in indices:
                assert TILE_VALUES[index][direction] == value


def test_sum_of_tile_values():
    # Each cell contributes its three stripe values when every line scores.
    total = int(TILE_ARRAY.sum())
    assert total == 27 * 15


def test_no_duplicate_tiles_in_round():
    rng = np.random.default_rng(1234)
    for _ in range(50):
        seq = rng.permutation(N_TILES)[:N_TILES_PER_ROUND]
        assert len(set(seq.tolist())) == N_TILES_PER_ROUND
        assert all(0 <= int(t) < N_TILES for t in seq)


def test_sun_moon_not_guessed():
    assert tiles.SUN_MOON is None
