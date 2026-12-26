"""Vectorised self-play for *Take It Easy*.

Deep MCTS is a poor fit here: the horizon is only 19 moves, the chance factor is
a uniform draw from a known bag, and each extra ply costs a factor of ~19.  A
policy/value network plus **one-ply lookahead** gets most of the search benefit
for a fraction of the cost:

* the policy head proposes moves;
* the value head scores each candidate child board in a *single batched forward
  pass* (all 19 children at once);
* the action is chosen by ``value + c * log(policy)`` -- a one-step,
  value-guided search that never builds a tree.

The value target is the realised final score, and the policy target is the
improved (value-ranked) action distribution, so the network learns from its own
one-ply improvement.  This is a single-agent variant of expert iteration.

All games in the batch advance in lockstep, so one Python iteration handles
thousands of decisions.
"""

from __future__ import annotations

import numpy as np
import torch

from ..board import N_CELLS
from ..numpy_batch import BatchGame
from ..tiles import N_TILES_PER_ROUND
from .net import NET_OUTPUT_SCALE, PolicyValueNet

__all__ = ["SelfPlayConfig", "play_games", "select_actions", "SelfPlayBatch", "leaf_values"]


class SelfPlayConfig:
    """Knobs for self-play."""

    def __init__(
        self,
        lookahead: bool = True,
        temperature: float = 1.0,
        value_weight: float = 1.0,
        policy_temperature: float = 1.0,
        epsilon: float = 0.0,
        max_candidates: int = 6,
        endgame_limit: int = 0,
        n_quantiles: int = 1,
        risk: float = 0.0,
        seed: int | None = None,
    ):
        #: Whether to refine the policy with a value-head lookahead.
        self.lookahead = lookahead
        #: Exploration temperature for the played move (0 = greedy).
        self.temperature = temperature
        self.value_weight = value_weight
        #: Temperature (in score points) of the improved policy target.
        self.policy_temperature = policy_temperature
        self.epsilon = epsilon
        #: Quantiles predicted by the value head (1 = scalar).  Only matters when
        #: the network was built distributionally.
        self.n_quantiles = max(1, int(n_quantiles))
        #: Risk-adjustment of the value used for lookahead / targets.  ``0`` is
        #: the mean, ``> 0`` favours the lower (CVaR-like) tail -- the consistent
        #: choice -- and ``< 0`` favours the upper tail.
        self.risk = float(risk)
        #: Evaluate only this many top-prior candidate moves.  The policy head
        #: already ranks the 19 cells, so scoring all of them is wasted work:
        #: this is what makes one-ply lookahead cheap enough for mass self-play.
        self.max_candidates = max(1, int(max_candidates))
        #: When the number of empty cells is at most this, replace the network's
        #: one-ply value estimate with the **exact** optimal action values
        #: (``exact_tail.exact_action_values``).  ``0`` disables it.  Exact play
        #: costs ``O(candidates * |bag| * optimal_value)`` per game, affordable
        #: in the tail and it removes the network's large endgame error.
        self.endgame_limit = int(endgame_limit)
        self.rng = np.random.default_rng(seed)


def leaf_values(net: PolicyValueNet, obs, risk: float):
    """Value estimates for a batch of (child) observations, risk-adjusted.

    ``risk == 0`` (or a scalar net) reproduces the historical mean value exactly.
    """
    if risk != 0.0 and getattr(net, "n_quantiles", 1) > 1:
        return net.risk_value(obs, risk)
    _, value = net(obs)
    return value


def _child_batch_observations(
    game, cells: np.ndarray, n_candidates: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build observations for every (game, candidate cell) pair.

    ``cells`` has shape ``(n_games, n_candidates)``.  The row ordering is
    row-major: output row ``i * n_candidates + j`` is game ``i`` with its hand
    tile placed on ``cells[i, j]``.

    Returns ``(obs, valid)`` with shapes ``(n_games * n_candidates, obs_size)``
    and ``(n_games * n_candidates, n_candidates)``.
    """
    from ..numpy_batch import observation_from_parts

    n = game.n
    boards = np.repeat(game.boards, n_candidates, axis=0)
    hand = np.repeat(game.hand, n_candidates)
    # Row-major index of each candidate placement.
    flat = np.arange(n * n_candidates)
    boards[flat, cells.reshape(-1)] = hand
    bag = np.repeat(game.bag, n_candidates, axis=0)
    left = np.repeat(np.maximum(game.left - 1, 0), n_candidates)
    obs = observation_from_parts(boards, bag, hand, left)
    # Legality is a property of the parent board, identical for every candidate.
    legal = game.mask()
    return obs, legal


@torch.no_grad()
def select_actions(
    net: PolicyValueNet,
    game: BatchGame,
    config: SelfPlayConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose an action for every game in ``game``.

    Returns ``(actions, policy_targets, chosen_values)`` where
    ``policy_targets`` is ``(n, 19)`` -- the improved distribution used as the
    training target.
    """
    obs = torch.from_numpy(game.observation())
    mask_np = game.mask()
    logits, value = net(obs)
    logits = logits.masked_fill(~torch.from_numpy(mask_np), -1e9)
    probs = torch.softmax(logits, dim=-1).numpy().astype(np.float64)

    if not config.lookahead:
        actions = _sample(probs, config)
        return actions, probs, value.numpy().astype(np.float64)

    # One-ply lookahead over the top-k prior moves only.  The policy head has
    # already ranked the cells, so scoring all 19 wastes compute on moves the
    # prior rejects; k=6 keeps the benefit at a third of the cost.
    n = game.n
    k = min(config.max_candidates, N_CELLS)
    rows = np.arange(n)[:, None]
    # Rank legal cells by prior and keep the best k.
    masked_probs = np.where(mask_np, probs, -np.inf)
    ranked = np.argsort(-masked_probs, axis=1)[:, :k]
    child_obs, _ = _child_batch_observations(game, ranked, k)
    child_value = leaf_values(net, torch.from_numpy(child_obs), config.risk)

    # Scatter the evaluated values back into full (n, 19) score arrays.  When
    # fewer than k cells are empty, ``ranked`` still contains occupied cells, so
    # legality must be re-applied here.
    scores = np.full((n, N_CELLS), -np.inf, dtype=np.float64)
    scores[rows, ranked] = child_value.numpy().reshape(n, k)
    scores = np.where(mask_np, scores, -np.inf)

    # Optional exact endgame: when few cells remain, replace the network's value
    # head with the true optimal action values.  Only the legality mask is used
    # (candidates are ignored), so the exact scores are correct for every cell.
    if config.endgame_limit > 0:
        empties_per_game = mask_np.sum(axis=1)
        need_exact = np.flatnonzero(empties_per_game <= config.endgame_limit)
        if need_exact.size:
            from ..baselines.exact_tail import exact_action_values

            for i in need_exact:
                bag = np.flatnonzero(game.bag[i]).astype(int).tolist()
                exact = exact_action_values(game.boards[i], bag, int(game.hand[i]))
                finite = np.isfinite(exact)
                scores[i, finite] = exact[finite]
    if config.epsilon > 0:
        noise = config.rng.standard_normal(scores.shape)
        scores = np.where(np.isfinite(scores), scores + config.epsilon * noise * 10.0, -np.inf)

    best = scores.argmax(axis=1)
    best_score = scores[np.arange(n), best]
    # Improved policy target: a softmax over candidate values, expressed in
    # score points so ``policy_temperature`` has a physical meaning.
    temperature = max(config.policy_temperature, 1e-3)
    weights = np.where(
        np.isfinite(scores), np.exp((scores - best_score[:, None]) / temperature), 0.0
    )
    targets = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)

    if config.temperature <= 1e-3:
        actions = best
    else:
        actions = np.empty(n, dtype=np.int64)
        for i in range(n):
            # Blend sampled exploration with the greedy choice.
            if config.temperature < 1.0 and config.rng.random() > config.temperature:
                actions[i] = best[i]
            else:
                actions[i] = config.rng.choice(N_CELLS, p=targets[i])
    chosen_values = scores[np.arange(n), actions]
    return actions.astype(np.int64), targets, chosen_values


def _sample(probs: np.ndarray, config: SelfPlayConfig) -> np.ndarray:
    n, cells = probs.shape
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        row = probs[i]
        total = row.sum()
        if total <= 0:  # pragma: no cover - always at least one legal move
            out[i] = 0
            continue
        out[i] = config.rng.choice(cells, p=row / total)
    return out


class SelfPlayBatch:
    """Collects training samples from a batch of simultaneous games."""

    def __init__(self, net: PolicyValueNet, config: SelfPlayConfig):
        self.net = net
        self.config = config
        self.observations: list[np.ndarray] = []
        self.policies: list[np.ndarray] = []
        self.values: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []

    def run(self, n_games: int) -> dict[str, np.ndarray]:
        """Play ``n_games`` rounds and return the collected dataset."""
        game = BatchGame(n_games, rng=self.config.rng)
        final_scores = np.zeros(n_games, dtype=np.float64)
        for _ in range(N_TILES_PER_ROUND):
            obs = game.observation()
            mask = game.mask()
            actions, targets, _ = select_actions(self.net, game, self.config)
            self.observations.append(obs)
            self.policies.append(targets.astype(np.float32))
            self.masks.append(mask.astype(np.float32))
            # Store a placeholder; the real value target is the final score.
            self.values.append(np.zeros(n_games, dtype=np.float32))
            game.place(actions)
        final_scores = game.scores().astype(np.float32)
        values = np.stack(self.values)
        values[:] = final_scores[None, :]
        return {
            "obs": np.concatenate(self.observations, axis=0),
            "policy": np.concatenate(self.policies, axis=0),
            "mask": np.concatenate(self.masks, axis=0),
            "value": values.reshape(-1) / NET_OUTPUT_SCALE,
            "scores": final_scores,
        }


def play_games(
    net: PolicyValueNet,
    n_games: int,
    config: SelfPlayConfig | None = None,
) -> dict[str, np.ndarray]:
    """Convenience wrapper around :class:`SelfPlayBatch`."""
    config = config or SelfPlayConfig()
    return SelfPlayBatch(net, config).run(n_games)
