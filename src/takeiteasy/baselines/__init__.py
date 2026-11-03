"""Reference agents used for benchmarking and as AlphaZero opponents.

Every agent implements the same tiny interface::

    action = agent.act(state)     # state is a takeiteasy.game.GameState

``state.legal_actions()`` gives a boolean mask of empty cells and
``state.current`` the tile in hand, so agents never need the environment.
"""

from __future__ import annotations

from .base import Agent, play_round
from .exact_tail import (
    DEFAULT_CLAIRVOYANT_LIMIT,
    DEFAULT_OPTIMAL_LIMIT,
    best_completion,
    clairvoyant_value,
    optimal_value,
)
from .expectimax_policy import ExpectimaxAgent
from .greedy_policy import GreedyAgent, placement_scores
from .mcts_policy import MCTSAgent, MCTSConfig
from .random_policy import RandomAgent

__all__ = [
    "DEFAULT_CLAIRVOYANT_LIMIT",
    "DEFAULT_OPTIMAL_LIMIT",
    "Agent",
    "ExpectimaxAgent",
    "GreedyAgent",
    "MCTSAgent",
    "MCTSConfig",
    "RandomAgent",
    "best_completion",
    "clairvoyant_value",
    "optimal_value",
    "placement_scores",
    "play_round",
]
