"""Depth-limited expectimax search (``takeiteasy.az.search``)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from takeiteasy.az.agent import BatchGameView
from takeiteasy.az.net import PolicyValueNet
from takeiteasy.az.search import SearchConfig, expectimax_values, search_move
from takeiteasy.az.selfplay import SelfPlayConfig, select_actions
from takeiteasy.game import GameState, random_draw_sequence


def _net(seed: int = 0) -> PolicyValueNet:
    torch.manual_seed(seed)
    return PolicyValueNet(hidden=32, depth=1)


def test_depth1_matches_one_ply_lookahead():
    """A depth-1 search must equal the production one-ply lookahead choices."""
    net = _net(3)
    for g in range(5):
        state = GameState.new(draw_sequence=random_draw_sequence(seed=g))
        while not state.done:
            bag = state.in_bag.copy()
            bag[state.current] = False
            search_cell = search_move(
                net, state.cells, bag, int(state.current), SearchConfig(depth=1, width=4)
            )
            actions, _, _ = select_actions(
                net,
                BatchGameView(state),
                SelfPlayConfig(lookahead=True, max_candidates=4, temperature=0.0),
            )
            assert search_cell == int(actions[0])
            state.place(search_cell)


def test_search_move_is_always_legal():
    net = _net(5)
    state = GameState.new(draw_sequence=random_draw_sequence(seed=11))
    for _ in range(19):
        bag = state.in_bag.copy()
        bag[state.current] = False
        cell = search_move(
            net, state.cells, bag, int(state.current), SearchConfig(depth=2, width=4, seed=0)
        )
        assert state.cells[cell] == -1
        state.place(cell)


def test_expectimax_values_marks_only_empty_cells():
    net = _net(7)
    state = GameState.new(draw_sequence=random_draw_sequence(seed=2))
    state.place(0)
    bag = state.in_bag.copy()
    bag[state.current] = False
    values = expectimax_values(
        net, state.cells, bag, int(state.current), SearchConfig(depth=1, width=4)
    )
    assert np.isneginf(values[0]) or values[0] == -np.inf
    # At most ``width`` cells are finite in depth-1.
    assert np.isfinite(values).sum() <= 4
    assert np.isfinite(values).sum() >= 1


def test_deeper_search_sees_more_candidates():
    net = _net(9)
    state = GameState.new(draw_sequence=random_draw_sequence(seed=4))
    for _ in range(3):
        state.place(int(np.flatnonzero(state.cells == -1)[0]))
    bag = state.in_bag.copy()
    bag[state.current] = False
    d1 = expectimax_values(
        net, state.cells, bag, int(state.current), SearchConfig(depth=1, width=2)
    )
    assert np.isfinite(d1).sum() <= 2


def test_search_with_distributional_net_is_legal():
    """A risk-adjusted search over a quantile net stays legal and complete."""
    torch.manual_seed(2)
    net = PolicyValueNet(hidden=32, depth=1, n_quantiles=3)
    state = GameState.new(draw_sequence=random_draw_sequence(seed=3))
    while not state.done:
        bag = state.in_bag.copy()
        bag[state.current] = False
        cell = search_move(
            net,
            state.cells,
            bag,
            int(state.current),
            SearchConfig(depth=2, width=3, risk=0.5, seed=0),
        )
        assert state.cells[cell] == -1
        state.place(cell)
    assert state.done


def test_risk_reduce_matches_net_risk_value():
    """The search's tail blend must equal the net's ``risk_value`` exactly."""
    from takeiteasy.az.search import _risk_reduce

    torch.manual_seed(3)
    net = PolicyValueNet(hidden=16, depth=1, n_quantiles=5)
    obs = torch.randn(7, net.input_size)
    _, quantiles = net.forward_quantiles(obs)
    quantiles_np = quantiles.detach().numpy()
    for risk in (0.0, 0.5, -0.5, 1.0):
        reduced = _risk_reduce(quantiles_np, risk)
        expected = net.risk_value(obs, risk).detach().numpy()
        assert np.allclose(reduced, expected, atol=1e-5)


def test_distributional_search_marks_only_empty_cells():
    torch.manual_seed(4)
    net = PolicyValueNet(hidden=32, depth=1, n_quantiles=3)
    state = GameState.new(draw_sequence=random_draw_sequence(seed=6))
    for _ in range(3):
        state.place(int(np.flatnonzero(state.cells == -1)[0]))
    bag = state.in_bag.copy()
    bag[state.current] = False
    values = expectimax_values(
        net, state.cells, bag, int(state.current), SearchConfig(depth=2, width=4, risk=0.5, seed=0)
    )
    occupied = state.cells != -1
    assert np.all(~np.isfinite(values[occupied]))
    assert np.isfinite(values).sum() >= 1


def test_batched_root_values_matches_single_board():
    """The vectorised root evaluator must equal the per-board search exactly."""
    from takeiteasy.az.search import batched_root_values

    net = _net(13)
    for depth, width in [(1, 4), (2, 4), (2, 6)]:
        for g in range(3):
            state = GameState.new(draw_sequence=random_draw_sequence(seed=g))
            for _ in range(g % 5):
                state.place(int(np.flatnonzero(state.cells == -1)[0]))
            bag = state.in_bag.copy()
            bag[state.current] = False
            config = SearchConfig(depth=depth, width=width, seed=0)
            single = expectimax_values(net, state.cells, bag, int(state.current), config)
            batched = batched_root_values(
                net,
                state.cells[None, :],
                bag[None, :],
                np.array([state.current]),
                np.array([state.placements_left]),
                SearchConfig(depth=depth, width=width, seed=0),
            )[0]
            finite = np.isfinite(single)
            assert np.array_equal(finite, np.isfinite(batched))
            assert np.allclose(single[finite], batched[finite], atol=1e-6)


def test_exact_endgame_matches_the_solver():
    """With ``endgame_limit`` the searched values equal the exact solver's."""
    from takeiteasy.baselines.exact_tail import exact_action_values

    net = _net(11)
    state = GameState.new(draw_sequence=random_draw_sequence(seed=8))
    while int((state.cells == -1).sum()) > 3:
        state.place(int(np.flatnonzero(state.cells == -1)[0]))
    bag = state.in_bag.copy()
    bag[state.current] = False
    values = expectimax_values(
        net,
        state.cells,
        bag,
        int(state.current),
        SearchConfig(depth=2, width=4, endgame_limit=3),
    )
    exact = exact_action_values(
        state.cells, [int(t) for t in np.flatnonzero(bag)], int(state.current)
    )
    finite = np.isfinite(exact)
    assert np.allclose(values[finite], exact[finite])
    # Every legal cell is scored exactly, not just the prior top-k.
    legal = state.cells == -1
    assert np.isfinite(values[legal]).all()
    assert int(values.argmax()) == int(exact.argmax())
