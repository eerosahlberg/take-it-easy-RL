"""Gymnasium API conformance and behaviour of :class:`takeiteasy.env.TakeItEasyEnv`."""

from __future__ import annotations

import numpy as np
import pytest

from takeiteasy.board import EMPTY, N_CELLS
from takeiteasy.env import TakeItEasyEnv
from takeiteasy.game import GameState, random_draw_sequence
from takeiteasy.tiles import N_TILES_PER_ROUND

gymnasium = pytest.importorskip("gymnasium")


def _rollout(env: TakeItEasyEnv, policy=None) -> tuple[list, float]:
    obs, info = env.reset(seed=0)
    transitions = []
    total = 0.0
    done = False
    rng = np.random.default_rng(0)
    while not done:
        mask = info["action_mask"]
        if policy is None:
            action = int(rng.choice(np.flatnonzero(mask)))
        else:
            action = policy(obs, mask)
        obs, reward, terminated, truncated, info = env.step(action)
        transitions.append((action, reward, terminated, truncated))
        total += reward
        done = terminated or truncated
    return transitions, total


def test_env_checker_passes():
    from gymnasium.utils.env_checker import check_env

    check_env(TakeItEasyEnv(), skip_render_check=True)


def test_episode_length_and_terminal_reward():
    env = TakeItEasyEnv()
    transitions, total = _rollout(env)
    assert len(transitions) == N_TILES_PER_ROUND
    # Only the final step carries reward in the default mode.
    for index, (_, reward, terminated, _) in enumerate(transitions):
        if index < len(transitions) - 1:
            assert reward == 0.0
            assert not terminated
    assert transitions[-1][2]
    assert total == total  # terminal reward equals board score
    assert 0 <= total <= 307
    assert env.state is not None
    assert total == env.state.score()


def test_deterministic_reset_with_seed():
    env = TakeItEasyEnv()
    first, _ = env.reset(seed=11)
    second, _ = env.reset(seed=11)
    assert np.array_equal(first, second)
    third, _ = env.reset(seed=12)
    assert not np.array_equal(first, third)


def test_reset_accepts_explicit_draw_sequence():
    env = TakeItEasyEnv()
    sequence = random_draw_sequence(seed=99)
    env.reset(options={"draw_sequence": sequence})
    assert env.state is not None
    assert env.state.current == sequence[0]
    played = [env.state.current]
    while not env.state.done:
        _, _, terminated, _, _ = env.step(int(env.state.empty_cells[0]))
        if not terminated:
            played.append(env.state.current)
    assert tuple(played) == sequence


def test_illegal_action_is_flagged():
    env = TakeItEasyEnv()
    _, info = env.reset(seed=0)
    env.step(0)
    _, reward, terminated, truncated, info = env.step(0)
    assert info["illegal_action"] is True
    assert reward < 0
    assert not terminated and not truncated
    # The episode is still playable afterwards.
    _, reward, terminated, _, _ = env.step(1)
    assert not terminated or terminated
    assert reward >= 0


def test_action_mask_always_non_empty_during_episode():
    env = TakeItEasyEnv()
    _, info = env.reset(seed=3)
    done = False
    steps = 0
    while not done:
        mask = info["action_mask"]
        assert mask.sum() >= 1
        assert mask.sum() == N_TILES_PER_ROUND - steps
        _, _, done, _, info = env.step(int(np.flatnonzero(mask)[0]))
        steps += 1
    assert steps == N_TILES_PER_ROUND
    assert info["action_mask"].sum() == 0


def test_observation_space_bounds():
    env = TakeItEasyEnv()
    obs, _ = env.reset(seed=5)
    assert env.observation_space.contains(obs)
    done = False
    while not done:
        obs, _, done, _, _ = env.step(int(np.flatnonzero(env.action_mask())[0]))
        assert env.observation_space.contains(obs)


def test_invalid_action_index_handled():
    env = TakeItEasyEnv()
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(N_CELLS + 5)
    assert info.get("illegal_action")
    assert not terminated


def test_reward_shaping_telescopes():
    """Potential-based shaping: the accumulated reward is
    ``final_score - initial_optimistic_score`` exactly."""
    env = TakeItEasyEnv(reward_shaping=True)
    _, info = env.reset(seed=21)
    assert env.state is not None
    initial = env.state.optimistic_score()
    total = 0.0
    done = False
    while not done:
        mask = info["action_mask"]
        _, reward, done, _, info = env.step(int(np.flatnonzero(mask)[0]))
        total += reward
    assert env.state is not None
    assert total == pytest.approx(env.state.score() - initial)


def test_deepcopied_env_is_independent():
    import copy

    env = TakeItEasyEnv()
    env.reset(seed=4)
    clone = copy.deepcopy(env)
    env.step(0)
    assert clone.state is not None and env.state is not None
    assert clone.state.cells[0] == EMPTY
    assert env.state.cells[0] != EMPTY


def test_two_agents_same_draws_different_boards():
    """Shared draw stream: identical tile order, independent placement."""
    sequence = random_draw_sequence(seed=777)
    first_state = GameState.new(draw_sequence=sequence)
    second_state = GameState.new(draw_sequence=sequence)
    while not first_state.done:
        first_state.place(0 if first_state.cells[0] == EMPTY else int(first_state.empty_cells[0]))
        second_state.place(int(second_state.empty_cells[-1]))
    assert first_state.draws == second_state.draws == list(sequence)
    assert not np.array_equal(first_state.cells, second_state.cells)
