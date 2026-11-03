"""Rule-level behaviour of :class:`takeiteasy.game.GameState`."""

from __future__ import annotations

import numpy as np
import pytest

from takeiteasy.board import EMPTY
from takeiteasy.game import GameState, random_draw_sequence
from takeiteasy.scoring import score_lines
from takeiteasy.tiles import N_TILES, N_TILES_PER_ROUND


def test_round_length():
    state = GameState.new(seed=1)
    assert state.placements_left == N_TILES_PER_ROUND
    for _ in range(N_TILES_PER_ROUND):
        state.place(int(state.empty_cells[0]))
    assert state.done
    assert state.placements_left == 0
    assert np.all(state.cells != EMPTY)


def test_no_tile_repeats_in_a_round():
    state = GameState.new(seed=2)
    while not state.done:
        state.place(int(state.empty_cells[0]))
    assert len(state.draws) == N_TILES_PER_ROUND
    assert len(set(state.draws)) == N_TILES_PER_ROUND


def test_draw_sequence_is_respected():
    sequence = random_draw_sequence(seed=42)
    state = GameState.new(draw_sequence=sequence)
    observed = []
    while not state.done:
        observed.append(state.current)
        state.place(int(state.empty_cells[0]))
    assert tuple(observed) == sequence


def test_seeded_draws_are_reproducible():
    first = GameState.new(seed=7)
    second = GameState.new(seed=7)
    other = GameState.new(seed=8)
    assert first.draws == second.draws
    assert first.draws != other.draws


def test_invalid_draw_sequences_rejected():
    with pytest.raises(ValueError):
        GameState.new(draw_sequence=(0, 1, 2))
    with pytest.raises(ValueError):
        GameState.new(draw_sequence=(0,) * N_TILES_PER_ROUND)
    with pytest.raises(ValueError):
        GameState.new(draw_sequence=tuple(range(N_TILES_PER_ROUND))[:-1] + (99,))


def test_cannot_place_on_occupied_cell():
    state = GameState.new(seed=3)
    state.place(0)
    with pytest.raises(ValueError):
        state.place(0)


def test_cannot_place_after_round_ends():
    state = GameState.new(seed=4)
    while not state.done:
        state.place(int(state.empty_cells[0]))
    with pytest.raises(ValueError):
        state.place(0)


def test_legal_actions_shrink():
    state = GameState.new(seed=5)
    for expected_empty in range(N_TILES_PER_ROUND, 0, -1):
        mask = state.legal_actions()
        assert mask.sum() == expected_empty
        state.place(int(state.empty_cells[0]))
    assert not state.legal_actions().any()


def test_copy_is_independent():
    state = GameState.new(seed=6)
    state.place(0)
    clone = state.copy()
    clone.place(1)
    assert state.cells[1] == EMPTY
    assert clone.cells[1] != EMPTY
    assert state.placements_left == clone.placements_left + 1


def test_copy_preserves_score_state():
    state = GameState.new(seed=7)
    for cell in range(5):
        state.place(cell)
    clone = state.copy()
    assert np.array_equal(clone.line_masks(), state.line_masks())
    assert clone.optimistic_score() == state.optimistic_score()
    # Finishing both boards through the same moves yields the same score.
    while not state.done:
        cell = int(state.empty_cells[0])
        state.place(cell)
        clone.place(cell)
    assert state.score() == clone.score()


def test_observation_shape_and_dtype():
    state = GameState.new(seed=8)
    obs = state.observation()
    assert obs.shape == (GameState.observation_size(),)
    assert obs.dtype == np.float32
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)


def test_observation_encodes_current_tile_and_bag():
    state = GameState.new(seed=9)
    obs = state.observation()
    size = GameState.observation_size()
    current = obs[size - N_TILES - 1 : size - 1]
    remaining = obs[size - N_TILES - 1 - N_TILES : size - N_TILES - 1]
    assert current.sum() == 1.0
    assert current[state.current] == 1.0
    assert remaining[state.current] == 0.0  # drawn tiles leave the bag
    assert remaining.sum() == N_TILES - 1


def test_key_distinguishes_states():
    first = GameState.new(seed=10)
    second = GameState.new(seed=10)
    assert first.key() == second.key()
    first.place(0)
    assert first.key() != second.key()


def test_score_matches_scoring_module():
    rng = np.random.default_rng(123)
    for _ in range(20):
        sequence = tuple(int(t) for t in rng.permutation(N_TILES)[:N_TILES_PER_ROUND])
        state = GameState.new(draw_sequence=sequence)
        rng_actions = np.random.default_rng()
        while not state.done:
            state.place(int(rng_actions.choice(state.empty_cells)))
        assert state.score() == int(score_lines(state.cells).sum())


def test_optimistic_score_dominates_final_score():
    rng = np.random.default_rng(321)
    for _ in range(20):
        state = GameState.new(seed=int(rng.integers(1_000_000)))
        while not state.done:
            assert state.optimistic_score() >= 0
            state.place(int(state.empty_cells[0]))
        assert state.optimistic_score() == state.score()


def test_first_draw_is_uniform():
    """The first tile drawn is uniform over all 27 tiles."""
    counts = np.zeros(N_TILES, dtype=np.int64)
    trials = 27000
    rng = np.random.default_rng(2025)
    for _ in range(trials):
        counts[GameState.new(rng=rng).current] += 1
    expected = trials / N_TILES
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))


def test_full_round_draws_are_uniform_without_replacement():
    """Over many rounds every tile is drawn 19/27 of the time."""
    counts = np.zeros(N_TILES, dtype=np.int64)
    rounds = 3000
    rng = np.random.default_rng(4048)
    for _ in range(rounds):
        state = GameState.new(rng=rng)
        while not state.done:
            state.place(int(state.empty_cells[0]))
        counts[state.draws] += 1
    expected = rounds * N_TILES_PER_ROUND / N_TILES
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))
