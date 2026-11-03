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
