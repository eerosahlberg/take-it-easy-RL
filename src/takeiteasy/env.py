"""Gymnasium environment for one round of *Take It Easy*.

The environment exposes the game as a single-agent MDP with chance: each step
the agent receives one tile (drawn from the remaining bag) and chooses an empty
cell.  Because the bag contents are public, the observation includes the exact
set of tiles that can still appear, which makes optimal play well defined.

Episode flow::

    obs, info = env.reset(seed=0)        # or env.reset(options={"draw_sequence": [...]})
    while not done:
        obs, reward, terminated, truncated, info = env.step(cell)
    # reward is 0 until the final step, then the board score (0..307)

The optional ``reward_shaping`` mode adds the change in the optimistic score
(:func:`takeiteasy.scoring.partial_score`); it is for diagnostics only and never
used for evaluation, since it changes the return.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .board import N_CELLS
from .game import GameState
from .scoring import cell_contributions, score_lines
from .tiles import N_TILES_PER_ROUND

__all__ = ["TakeItEasyEnv", "register"]


class TakeItEasyEnv(gym.Env):
    """A single round of *Take It Easy*."""

    metadata = {"render_modes": ["ansi", "human"], "render_fps": 4}

    def __init__(self, reward_shaping: bool = False, illegal_action_penalty: float = 0.0):
        super().__init__()
        self.reward_shaping = reward_shaping
        self.illegal_action_penalty = float(illegal_action_penalty)
        self.action_space = gym.spaces.Discrete(N_CELLS)
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(GameState.observation_size(),),
            dtype=np.float32,
        )
        self.state: GameState | None = None
        self._previous_optimistic = 0
        self._max_steps = N_TILES_PER_ROUND

    # ------------------------------------------------------------------ core
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        draw_sequence = options.get("draw_sequence")
        if draw_sequence is not None:
            self.state = GameState.new(draw_sequence=draw_sequence)
        else:
            rng = np.random.default_rng(seed) if seed is not None else self.np_random
            self.state = GameState.new(rng=rng)
        self._previous_optimistic = self.state.optimistic_score()
        return self.state.observation(), self._info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.state is not None, "call reset() before step()"
        state = self.state
        if state.done:
            raise RuntimeError("episode is over; call reset()")

        action = int(action)
        legal = state.legal_actions()
        if not 0 <= action < N_CELLS or not legal[action]:
            penalty = self.illegal_action_penalty
            obs = state.observation()
            info = self._info()
            info["illegal_action"] = True
            return obs, -abs(penalty) - 1.0, False, False, info

        state.place(action)
        terminated = state.done
        if not self.reward_shaping:
            # Sparse reward: nothing until the board is complete.
            reward = float(state.score()) if terminated else 0.0
        else:
            # Potential-based shaping on the optimistic score.  The terminal
            # step closes the gap to the real score, so the accumulated reward
            # telescopes to exactly the board score.
            target = float(state.score()) if terminated else float(state.optimistic_score())
            reward = target - self._previous_optimistic
            self._previous_optimistic = target
        info = self._info()
        return state.observation(), reward, terminated, False, info

    def _info(self) -> dict[str, Any]:
        assert self.state is not None
        state = self.state
        return {
            "action_mask": state.legal_actions(),
            "current_tile": -1 if state.current is None else int(state.current),
            "placements_left": int(state.placements_left),
            "score": int(state.score()) if state.done else None,
            "score_so_far": int(self._breakdown().sum()),
        }

    def _breakdown(self) -> np.ndarray:
        assert self.state is not None
        return score_lines(self.state.cells)

    def action_mask(self) -> np.ndarray:
        assert self.state is not None
        return self.state.legal_actions()

    # --------------------------------------------------------------- helpers
    def cell_contributions(self) -> np.ndarray:
        """Per-cell score contribution of the current (finished) board."""
        assert self.state is not None
        return cell_contributions(self.state.cells)

    def render(self) -> str:  # type: ignore[override]
        from .render import render_board

        assert self.state is not None
        return render_board(self.state.cells, current=self.state.current)


def register() -> None:
    """Register the environment with Gymnasium (idempotent)."""
    from gymnasium.envs.registration import register as _register

    try:
        _register(id="TakeItEasy-v0", entry_point="takeiteasy.env:TakeItEasyEnv")
    except Exception:  # pragma: no cover - already registered
        pass
