"""Policy-guided depth-limited expectimax with the value net as leaf evaluator.

The training loop uses *one-ply* lookahead: place the tile, score the child board
with the value head over the top-k cells **ranked by the policy prior**.  The
prior ranking is load-bearing -- scoring all 19 cells scores *worse* (98 vs 103
at k=19/4 on the same draws), because the noisy value head only ranks the
near-tied top moves correctly and the prior filters its noise elsewhere.

This module keeps that structure but searches ``depth`` placement levels before
consulting the value head, averaging the next draw **exactly** over the bag:

    V_1(board, bag, hand) = V_net(board + hand @ cell)             (prior top-k cells)

    V_2(board, bag, hand) = mean_{t ~ bag} max_{cell} V_1(board + hand@cell, bag\\t, t)

Depth-2 is fully vectorised: the prior for every (candidate, next-draw) pair is
computed in one forward, and all depth-2 leaf boards are scored in a second, so a
whole depth-2 decision costs a handful of forwards rather than thousands.

:func:`root_policy_target` returns a soft policy over cells from the searched
values, so the same search can generate *training targets* -- the route to
distilling deeper search back into a net.
"""

from __future__ import annotations

import numpy as np
import torch

from ..board import EMPTY, N_CELLS
from ..numpy_batch import observation_from_parts
from ..scoring import score_lines
from .net import PolicyValueNet

__all__ = [
    "SearchConfig",
    "expectimax_values",
    "search_move",
    "root_policy_target",
    "root_value_target",
]


class SearchConfig:
    """Depth/width of the expectimax search."""

    def __init__(
        self,
        depth: int = 2,
        width: int = 4,
        temperature: float = 6.0,
        chance_samples: int = 0,
        endgame_limit: int = 0,
        seed: int | None = None,
    ):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = int(depth)
        self.width = int(width)
        #: Softmax temperature (in score points) for the policy target.
        self.temperature = float(temperature)
        #: Beyond the root ply, average over at most this many randomly sampled
        #: draws instead of the whole bag.  ``0`` means exact (all draws), which
        #: is affordable only for depth <= 2.  Sampling is what makes depth 3+
        #: tractable; it is unbiased over the uniform draw.
        self.chance_samples = int(chance_samples)
        #: When at most this many cells remain, return the **exact** optimal
        #: action values instead of searching (0 = off).  Combines deep search
        #: (opening) with provably optimal play (tail).
        self.endgame_limit = int(endgame_limit)
        self.seed = seed
        self.rng = np.random.default_rng(seed)


def _net_policy(net: PolicyValueNet, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits, _ = net(torch.from_numpy(obs))
    return logits.numpy()


def _net_value(net: PolicyValueNet, boards, bag_bits, hand, left) -> np.ndarray:
    """Value-net estimates for a batch of boards, chunked over ``batch_size``.

    ``hand`` may be a scalar or a per-row array; ``bag_bits`` may be a single
    ``(27,)`` mask or a per-row ``(n, 27)`` array.
    """
    n = boards.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    bag_arr = np.asarray(bag_bits)
    if bag_arr.ndim == 1:
        bag_arr = np.broadcast_to(bag_arr, (n, bag_arr.size))
    hand_arr = np.asarray(hand, dtype=np.int64)
    if hand_arr.ndim == 0:
        hand_arr = np.full(n, int(hand_arr), dtype=np.int64)
    left_arr = np.asarray(left, dtype=np.int64)
    if left_arr.ndim == 0:
        left_arr = np.full(n, int(max(int(left_arr), 0)), dtype=np.int64)
    obs = observation_from_parts(boards, bag_arr, hand_arr, left_arr)
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, 20000):
            _, value = net(torch.from_numpy(obs[start : start + 20000]))
            out[start : start + 20000] = value.numpy()
    return out


def _observation(board, bag_bits, hand, left) -> np.ndarray:
    return observation_from_parts(
        board[None, :], bag_bits[None, :], np.array([hand]), np.array([left])
    )


def _top_cells(logits_row: np.ndarray, board: np.ndarray, width: int) -> np.ndarray:
    masked = np.where(board == EMPTY, logits_row, -np.inf)
    return np.argsort(-masked)[:width]


def _expand_depth1(net, board, bag_bits, hand, empties, width):
    """Prior-top cells and their value-net estimates at one lookahead level."""
    logits = _net_policy(net, _observation(board, bag_bits, hand, empties - 1))[0]
    cand = _top_cells(logits, board, min(width, empties))
    boards = np.repeat(board[None, :], cand.size, axis=0)
    boards[np.arange(cand.size), cand] = hand
    values = _net_value(net, boards, bag_bits, hand, empties - 1)
    return cand, values


def _leaf_max(net, boards, bags, hands) -> np.ndarray:
    """Per-node max over cells of the value-net estimate for the placed child.

    Boards that are already full score their true final score (a leaf reached
    when no placement remains), so the ``-inf`` "no candidate" case only ever
    arises for a genuinely full node, never for a full *child*.
    """
    n = boards.shape[0]
    out = np.full(n, -np.inf, dtype=np.float64)
    has_empty = (boards == EMPTY).any(axis=1)
    if not has_empty.any():
        return np.array([float(score_lines(b).sum()) for b in boards])
    empty_boards = boards[has_empty]
    empty_hands = hands[has_empty]
    empty_bags = bags[has_empty]
    ne = empty_boards.shape[0]
    left = (empty_boards == EMPTY).sum(axis=1) - 1
    child_boards = np.repeat(empty_boards, N_CELLS, axis=0)
    cells = np.tile(np.arange(N_CELLS), ne)
    child_boards[np.arange(ne * N_CELLS), cells] = np.repeat(empty_hands, N_CELLS)
    values = _net_value(
        net,
        child_boards,
        np.repeat(empty_bags, N_CELLS, axis=0),
        np.repeat(empty_hands, N_CELLS),
        np.repeat(left, N_CELLS),
    ).reshape(ne, N_CELLS)
    legal = empty_boards == EMPTY
    values = np.where(legal, values, -np.inf)
    out[has_empty] = values.max(axis=1)
    # Full boards keep their exact score.
    full = ~has_empty
    out[full] = [float(score_lines(b).sum()) for b in boards[full]]
    return out


def _search_batch(net, boards, bags, hands, depth, width, rng=None, samples=0) -> np.ndarray:
    """Batched expectimax: value of each decision node (board, bag, hand).

    ``depth`` counts placement levels remaining.  Beyond depth 1, chance nodes
    over all remaining draws are averaged exactly; when ``samples > 0`` at most
    that many draws are sampled uniformly instead, which keeps depth 3+ small.
    """
    n = boards.shape[0]
    if depth <= 1:
        return _leaf_max(net, boards, bags, hands)

    # Expand each node to its ``width`` prior-best cells (decision -> children).
    left_feat = (boards == EMPTY).sum(axis=1) - 1
    obs = observation_from_parts(
        boards, bags, hands, np.maximum(left_feat, 0)
    )
    logits = _net_policy(net, obs)
    cells = np.empty((n, width), dtype=np.int64)
    for i in range(n):
        cells[i] = _top_cells(logits[i], boards[i], width)
    child_boards = np.repeat(boards, width, axis=0)
    child_boards[np.arange(n * width), cells.reshape(-1)] = np.repeat(hands, width)
    child_bags = np.repeat(bags, width, axis=0)

    # Chance: for every child and every possible next draw, a new decision node.
    total = 0
    draw_lists = []
    for i in range(n):
        draws = np.flatnonzero(bags[i])
        if samples > 0 and draws.size > samples:
            draws = rng.choice(draws, size=samples, replace=False)
        draw_lists.append(draws)
        total += int(draws.size) * width
    if total == 0:
        return _leaf_max(net, boards, bags, hands)
    g_boards = np.empty((total, N_CELLS), dtype=np.int64)
    g_bags = np.empty((total, bags.shape[1]), dtype=bool)
    g_hands = np.empty(total, dtype=np.int64)
    child_idx = np.empty(total, dtype=np.int64)
    cursor = 0
    for i in range(n):
        draws = draw_lists[i]
        m = int(draws.size)
        if m == 0:
            continue
        for ci in range(width):
            child = i * width + ci
            g_boards[cursor : cursor + m] = child_boards[child]
            block = np.repeat(child_bags[child][None, :], m, axis=0)
            block[np.arange(m), draws] = False
            g_bags[cursor : cursor + m] = block
            g_hands[cursor : cursor + m] = draws
            child_idx[cursor : cursor + m] = child
            cursor += m

    g_values = _search_batch(
        net, g_boards, g_bags, g_hands, depth - 1, width, rng=rng, samples=samples
    )

    # Average over draws per child, then max over children per node.
    child_value = np.zeros(n * width, dtype=np.float64)
    counts = np.zeros(n * width, dtype=np.float64)
    np.add.at(child_value, child_idx, g_values)
    np.add.at(counts, child_idx, 1.0)
    child_value = np.where(counts > 0, child_value / counts, -np.inf)
    return child_value.reshape(n, width).max(axis=1)


def expectimax_values(
    net: PolicyValueNet,
    board: np.ndarray,
    bag_bits: np.ndarray,
    hand: int,
    config: SearchConfig,
) -> np.ndarray:
    """Values of placing the in-hand tile on candidate cells (``-inf`` else)."""
    board = np.asarray(board, dtype=np.int64)
    bag_bits = np.asarray(bag_bits, dtype=bool)
    empties = int((board == EMPTY).sum())
    out = np.full(N_CELLS, -np.inf, dtype=np.float64)
    if empties == 0:
        return out
    hand = int(hand)
    width = config.width

    # Exact endgame: when few cells remain, play provably optimally rather than
    # trusting the (noisy) leaf values.  Cheap here and strictly dominates.
    if 0 < config.endgame_limit and empties <= config.endgame_limit:
        from ..baselines.exact_tail import exact_action_values

        pool = [int(t) for t in np.flatnonzero(bag_bits)]
        exact = exact_action_values(board, pool, hand)
        finite = np.isfinite(exact)
        out[finite] = exact[finite]
        return out

    if config.depth <= 1:
        cand, values = _expand_depth1(net, board, bag_bits, hand, empties, width)
        out[cand] = values
        return out

    cand1, _ = _expand_depth1(net, board, bag_bits, hand, empties, width)
    b1 = np.repeat(board[None, :], cand1.size, axis=0)
    b1[np.arange(cand1.size), cand1] = hand
    draws = np.flatnonzero(bag_bits)
    if draws.size == 0:
        _, leaf = _expand_depth1(net, board, bag_bits, hand, empties, width)
        out[cand1] = leaf
        return out

    # Build decision nodes for the next ply: (child board, bag\\tile, tile).
    total = cand1.size * draws.size
    nodes = np.repeat(b1, draws.size, axis=0)
    node_bags = np.repeat(bag_bits[None, :], total, axis=0)
    node_hands = np.tile(draws, cand1.size)
    node_bags[np.arange(total), node_hands] = False
    node_values = _search_batch(
        net, nodes, node_bags, node_hands, config.depth - 1, width,
        rng=config.rng, samples=config.chance_samples,
    )
    out[cand1] = node_values.reshape(cand1.size, draws.size).mean(axis=1)
    return out


def root_policy_target(
    net: PolicyValueNet,
    board: np.ndarray,
    bag_bits: np.ndarray,
    hand: int,
    config: SearchConfig,
) -> np.ndarray:
    """Soft policy over cells from the searched values (for distillation)."""
    values = expectimax_values(net, board, bag_bits, hand, config)
    finite = np.isfinite(values)
    target = np.zeros(N_CELLS, dtype=np.float64)
    if not finite.any():  # pragma: no cover - defensive
        target[int(np.flatnonzero(board == EMPTY)[0])] = 1.0
        return target
    best = values[finite].max()
    temperature = max(config.temperature, 1e-3)
    weights = np.where(finite, np.exp((values - best) / temperature), 0.0)
    return weights / weights.sum()


def root_value_target(
    net: PolicyValueNet,
    board: np.ndarray,
    bag_bits: np.ndarray,
    hand: int,
    config: SearchConfig,
) -> float:
    """Optimal expected score of the current decision under the search.

    This is ``max_cell V_d(board, bag, hand)`` -- the value the *value head*
    should predict for the current board if it were as good as a ``d``-ply
    search.  Training on it (value bootstrapping) lets a cheaper 1-ply search
    inherit a deeper search's strength.
    """
    values = expectimax_values(net, board, bag_bits, hand, config)
    finite = np.isfinite(values)
    if not finite.any():  # pragma: no cover - defensive
        return 0.0
    return float(values[finite].max())


def search_move(
    net: PolicyValueNet,
    board: np.ndarray,
    bag_bits: np.ndarray,
    hand: int,
    config: SearchConfig,
) -> int:
    """Greedy cell choice under prior-guided expectimax."""
    values = expectimax_values(net, board, bag_bits, hand, config)
    finite = np.isfinite(values)
    if not finite.any():  # pragma: no cover - defensive
        return int(np.flatnonzero(board == EMPTY)[0])
    return int(values.argmax())
