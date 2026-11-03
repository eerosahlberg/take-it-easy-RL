"""The vectorised batch simulator must agree with the scalar implementation."""

from __future__ import annotations

import numpy as np
import pytest

from takeiteasy.board import EMPTY, N_CELLS
from takeiteasy.game import GameState, random_draw_sequence
from takeiteasy.numpy_batch import (
    BatchGame,
    line_masks_batch,
    observation_from_parts,
    scores_batch,
)
from takeiteasy.scoring import feasible_masks, partial_score, score_lines
from takeiteasy.tiles import N_TILES, N_TILES_PER_ROUND


def test_scores_match_scalar():
    rng = np.random.default_rng(0)
    boards = np.array([rng.permutation(N_TILES)[:N_CELLS] for _ in range(200)])
    expected = np.array([int(score_lines(b).sum()) for b in boards])
    assert np.array_equal(scores_batch(boards), expected)


def test_line_masks_match_scalar_on_partial_boards():
    rng = np.random.default_rng(1)
    boards = np.array([rng.permutation(N_TILES)[:N_CELLS] for _ in range(100)])
    for cut in (0, 5, 13, 19):
        partial = boards.copy()
        partial[:, cut:] = EMPTY
        expected = np.array([feasible_masks(b) for b in partial])
        assert np.array_equal(line_masks_batch(partial), expected)


def test_observation_matches_scalar_game_state():
    sequence = random_draw_sequence(seed=5)
    state = GameState.new(draw_sequence=sequence)
    game = BatchGame(1, sequences=np.array([sequence]))
    for _ in range(N_TILES_PER_ROUND):
        assert np.allclose(game.observation()[0], state.observation(), atol=1e-6)
        cell = int(state.empty_cells[0])
        state.place(cell)
        game.place(np.array([cell]))


def test_batch_games_are_independent():
    game = BatchGame(8, seed=3)
    before = game.boards.copy()
    game.place(np.zeros(8, dtype=np.int64))
    assert np.all(before[:, 1:] == game.boards[:, 1:])
    assert np.all(game.boards[:, 0] != EMPTY)


def test_shared_sequence_batch_matches_scalar_scores():
    rng = np.random.default_rng(9)
    sequences = np.array(
        [rng.permutation(N_TILES)[:N_TILES_PER_ROUND] for _ in range(10)]
    )
    game = BatchGame(10, sequences=sequences)
    states = [GameState.new(draw_sequence=tuple(int(t) for t in seq)) for seq in sequences]
    while not game.done:
        cells = np.array([int(state.empty_cells[0]) for state in states])
        game.place(cells)
        for state, cell in zip(states, cells, strict=True):
            state.place(int(cell))
    assert np.array_equal(game.scores(), np.array([state.score() for state in states]))
    assert np.array_equal(game.boards, np.stack([state.cells for state in states]))


def test_illegal_placement_rejected():
    game = BatchGame(2, seed=0)
    game.place(np.zeros(2, dtype=np.int64))
    with pytest.raises(ValueError):
        game.place(np.zeros(2, dtype=np.int64))


def test_mask_shrinks_with_placements():
    game = BatchGame(4, seed=1)
    expected = N_TILES_PER_ROUND
    while not game.done:
        assert np.all(game.mask().sum(axis=1) == expected)
        game.place(np.argmax(game.mask(), axis=1))
        expected -= 1
    assert not game.mask().any()


def test_optimistic_bound_matches_scalar():
    rng = np.random.default_rng(4)
    boards = np.array([rng.permutation(N_TILES)[:N_CELLS] for _ in range(50)])
    for cut in (0, 7, 15):
        partial = boards.copy()
        partial[:, cut:] = EMPTY
        expected = np.array([partial_score(b) for b in partial])
        assert np.array_equal(game_optimistic(partial), expected)


def game_optimistic(boards: np.ndarray) -> np.ndarray:
    from takeiteasy.numpy_batch import optimistic_scores_batch

    return optimistic_scores_batch(boards)


def test_observation_from_parts_shape():
    game = BatchGame(5, seed=2)
    obs = observation_from_parts(game.boards, game.bag, game.hand, game.left)
    assert obs.shape == game.observation().shape
    assert obs.dtype == np.float32
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
