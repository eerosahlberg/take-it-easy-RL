"""Chance-aware MCTS (PUCT) for *Take It Easy*.

The tree alternates two node types:

* **decision nodes** (``DecisionNode``) -- a tile is in hand, one child per
  playable cell;
* **chance nodes** (``ChanceNode``) -- the next tile is drawn uniformly from the
  bag.

Chance handling is the only place this game deviates from standard MCTS.  Three
regimes are used, chosen by how many cells are still empty:

======================  =========================================================
empty cells             chance handling
======================  =========================================================
``> exact_limit``       one sampled draw per simulation (root sampling)
``<= exact_limit``      ``chance_value``: exact expectation over all draws
======================  =========================================================

Sampling keeps the tree small early, while the exact solver removes endgame
noise where it matters most.  Children are created lazily: a decision node
expands on its first visit, a chance node expands the drawn tile only.

This agent is the strongest non-learned reference.  The AlphaZero agent in
:mod:`takeiteasy.az` reuses the same tree semantics with a neural evaluator, so
this module doubles as its specification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..board import EMPTY, N_CELLS
from ..game import GameState
from ..scoring import partial_score, score_lines
from .exact_tail import chance_value

__all__ = ["MCTSAgent", "MCTSConfig", "move_prior"]


@dataclass
class MCTSConfig:
    """Search budget and exploration constants."""

    simulations: int = 200
    c_puct: float = 1.5
    #: Exact expectation is affordable for at most this many empty cells
    #: (measured: ~5e-2 s at 3, ~1.6 s at 4, ~33 s at 5).
    exact_limit: int = 3
    prior_scale: float = 40.0

    def __post_init__(self) -> None:
        if self.simulations < 1:
            raise ValueError("simulations must be positive")
        if self.exact_limit < 0:
            raise ValueError("exact_limit must be non-negative")


def move_prior(cells: np.ndarray, tile: int) -> np.ndarray:
    """Normalised prior over cells from the one-ply optimistic-score gain."""
    from .greedy_policy import placement_scores

    scores = placement_scores(cells, tile)
    finite = np.isfinite(scores)
    prior = np.zeros(N_CELLS)
    if not finite.any():  # pragma: no cover - no empty cell
        return prior
    weights = np.exp((scores[finite] - scores[finite].max()) / 40.0)
    prior[finite] = weights / weights.sum()
    return prior


@dataclass
class DecisionNode:
    """A tile is in hand; the agent must choose a cell."""

    cells: np.ndarray
    tile: int
    bag: tuple[int, ...]
    prior: np.ndarray
    children: dict[int, ChanceNode] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0
    expanded: bool = False

    @property
    def value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    @property
    def empties(self) -> np.ndarray:
        return np.flatnonzero(self.cells == EMPTY)


@dataclass
class ChanceNode:
    """The next tile will be drawn uniformly from ``bag``."""

    cells: np.ndarray
    bag: tuple[int, ...]
    children: dict[int, DecisionNode] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0

    @property
    def value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class MCTSAgent:
    """PUCT with explicit chance nodes and an exact endgame."""

    name = "mcts"

    def __init__(self, config: MCTSConfig | None = None, seed: int | None = None):
        self.config = config or MCTSConfig()
        self.rng = np.random.default_rng(seed)
        self._exact_cache: dict[tuple, float] = {}

    def _exact_chance(self, cells: np.ndarray, bag: tuple[int, ...]) -> float:
        key = (tuple(int(c) for c in cells), bag)
        cached = self._exact_cache.get(key)
        if cached is not None:
            return cached
        value = chance_value(cells, bag)
        self._exact_cache[key] = value
        return value

    # ------------------------------------------------------------------- api
    def act(self, state: GameState) -> int:
        values, visits = self.search(state)
        legal = np.flatnonzero(np.isfinite(values))
        if legal.size == 0:  # pragma: no cover - defensive
            return int(self.rng.choice(np.flatnonzero(state.legal_actions())))
        return int(max(legal.tolist(), key=lambda c: (visits[c], values[c], -c)))

    def search(self, state: GameState) -> tuple[np.ndarray, np.ndarray]:
        """Return per-cell mean values and visit counts for the current decision."""
        assert state.current is not None
        cells = state.cells.copy()
        bag = tuple(int(t) for t in np.flatnonzero(state.in_bag))
        root = DecisionNode(
            cells=cells,
            tile=int(state.current),
            bag=bag,
            prior=move_prior(cells, int(state.current)),
        )
        values = np.full(N_CELLS, np.nan)
        visits = np.zeros(N_CELLS, dtype=np.int64)

        if root.empties.size - 1 <= self.config.exact_limit:
            # Exact: value each move by its true expected score.
            for cell in root.empties:
                trial = cells.copy()
                trial[int(cell)] = root.tile
                values[cell] = self._exact_chance(trial, bag)
                visits[cell] = 1
            return values, visits

        for _ in range(self.config.simulations):
            value = self._visit_decision(root)
            root.visits += 1
            root.value_sum += value

        for cell, child in root.children.items():
            values[cell] = child.value
            visits[cell] = child.visits
        return values, visits

    # ----------------------------------------------------------------- tree
    def _visit_decision(self, node: DecisionNode) -> float:
        empties = node.empties
        if empties.size == 0:
            return float(score_lines(node.cells).sum())

        if not node.expanded:
            node.expanded = True
            for cell in empties:
                trial = node.cells.copy()
                trial[int(cell)] = node.tile
                node.children[int(cell)] = ChanceNode(cells=trial, bag=node.bag)

        total = sum(child.visits for child in node.children.values())
        sqrt_total = math.sqrt(total) if total else 0.0
        best_cell, best_score = -1, -np.inf
        for cell, child in node.children.items():
            q = child.value if child.visits else partial_score(child.cells)
            u = self.config.c_puct * node.prior[cell] * (sqrt_total + 1e-8) / (1 + child.visits)
            score = q + u
            if score > best_score:
                best_cell, best_score = cell, score

        value = self._visit_chance(node.children[best_cell])
        node.value_sum += value
        return value

    def _visit_chance(self, node: ChanceNode) -> float:
        empties = int((node.cells == EMPTY).sum())
        if empties == 0:
            return float(score_lines(node.cells).sum())
        if empties <= self.config.exact_limit:
            value = self._exact_chance(node.cells, node.bag)
            node.visits += 1
            node.value_sum += value
            return value

        if not node.bag:
            return float(score_lines(node.cells).sum())

        # Root sampling: one representative draw.
        tile = int(node.bag[self.rng.integers(len(node.bag))])
        bag = tuple(t for t in node.bag if t != tile)
        child = node.children.get(tile)
        if child is None:
            child = DecisionNode(
                cells=node.cells,
                tile=tile,
                bag=bag,
                prior=move_prior(node.cells, tile),
            )
            node.children[tile] = child
        value = self._visit_decision(child)
        node.visits += 1
        node.value_sum += value
        return value
