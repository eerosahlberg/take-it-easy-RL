"""Neural agent: wraps :class:`PolicyValueNet` in the common ``Agent`` protocol.

Play uses the value head with one-ply lookahead (see
:mod:`takeiteasy.az.selfplay` for why this replaces deep MCTS).  A single game
state is promoted to a batch of one, so the same code path is used for training
and for play/evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..game import GameState
from .net import PolicyValueNet, net_from_config
from .search import SearchConfig, search_move
from .selfplay import SelfPlayConfig, select_actions

__all__ = ["NeuralAgent", "BatchGameView"]


class BatchGameView:
    """Adapter exposing a :class:`GameState` as a one-game batch.

    :func:`select_actions` operates on :class:`~takeiteasy.numpy_batch.BatchGame`;
    this view provides the handful of attributes it needs without copying the
    state class, so play and training share one implementation.
    """

    def __init__(self, state: GameState):
        self.n = 1
        self.boards = state.cells[None, :]
        self.bag = state.in_bag[None, :]
        self.hand = np.array([state.current if state.current is not None else 0])
        self.left = np.array([state.placements_left])
        self.rng = np.random.default_rng(0)
        self.rows = np.arange(1)

    def mask(self) -> np.ndarray:
        return self.boards == -1

    def observation(self) -> np.ndarray:
        from ..numpy_batch import observation_from_parts

        return observation_from_parts(self.boards, self.bag, self.hand, self.left)


class NeuralAgent:
    """Plays with a trained policy/value network."""

    name = "neural"

    def __init__(
        self,
        net: PolicyValueNet | None = None,
        lookahead: bool = True,
        temperature: float = 0.0,
        name: str = "neural",
        max_candidates: int = 6,
        endgame_limit: int = 0,
        search_depth: int = 1,
        search_width: int = 4,
        search_chance_samples: int = 0,
        risk: float = 0.0,
    ):
        self.net = net if net is not None else PolicyValueNet(hidden=128, depth=2)
        self.net.eval()
        self.config = SelfPlayConfig(
            lookahead=lookahead,
            temperature=temperature,
            policy_temperature=6.0,
            max_candidates=max_candidates,
            endgame_limit=endgame_limit,
            n_quantiles=getattr(self.net, "n_quantiles", 1),
            risk=risk,
        )
        #: Multi-ply expectimax search at play time (1 = the one-ply lookahead).
        self.search_config = SearchConfig(
            depth=search_depth, width=search_width, endgame_limit=endgame_limit, risk=risk,
            chance_samples=search_chance_samples, seed=0,
        )
        self.search_depth = int(search_depth)
        self.name = name

    @torch.no_grad()
    def act(self, state: GameState) -> int:
        if state.current is None:  # pragma: no cover - guarded by callers
            raise ValueError("no tile in hand")
        if self.search_depth > 1:
            bag_bits = state.in_bag.copy()
            bag_bits[state.current] = False
            return search_move(
                self.net, state.cells, bag_bits, int(state.current), self.search_config
            )
        actions, _, _ = select_actions(self.net, BatchGameView(state), self.config)
        return int(actions[0])

    @classmethod
    def load(cls, path: str | Path, name: str = "neural", **kwargs) -> NeuralAgent:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        net = net_from_config(payload["config"])
        net.load_state_dict(payload["state_dict"])
        return cls(net=net, name=name, **kwargs)
