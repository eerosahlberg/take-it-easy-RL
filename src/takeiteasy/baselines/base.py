"""Shared agent protocol and playback helper."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..game import GameState

__all__ = ["Agent", "play_round"]


@runtime_checkable
class Agent(Protocol):
    """Anything that can choose a cell for the tile currently in hand."""

    name: str

    def act(self, state: GameState) -> int:
        """Return the cell index to place ``state.current`` on."""
        ...


def play_round(agent: Agent, state: GameState, max_steps: int | None = None) -> GameState:
    """Play ``state`` to completion with ``agent`` and return it."""
    steps = 0
    while not state.done:
        action = int(agent.act(state))
        state.place(action)
        steps += 1
        if max_steps is not None and steps >= max_steps:  # pragma: no cover
            break
    return state


def legal_cells(state: GameState, rng: np.random.Generator | None = None) -> np.ndarray:
    """The empty cells of ``state``, in index order."""
    return np.flatnonzero(state.legal_actions())


def softmax_from_scores(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Turn arbitrary scores into a distribution over legal entries."""
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    if not finite.any():
        raise ValueError("no legal action to sample")
    shifted = np.where(finite, scores, -np.inf)
    shifted = (shifted - shifted[finite].max()) / max(temperature, 1e-9)
    weights = np.where(finite, np.exp(shifted), 0.0)
    return weights / weights.sum()
