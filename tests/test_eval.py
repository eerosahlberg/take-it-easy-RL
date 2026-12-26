"""Benchmarking, confidence intervals, Elo and the shared-draw league."""

from __future__ import annotations

import numpy as np
import pytest

from takeiteasy.baselines import GreedyAgent, RandomAgent
from takeiteasy.eval.benchmark import (
    BenchmarkResult,
    confidence_interval,
    head_to_head,
    make_sequences,
    run_benchmark,
    summary,
)
from takeiteasy.eval.elo import EloTable, expected_score
from takeiteasy.eval.match import (
    MatchStats,
    match_head_to_head,
    match_stats,
    match_summary,
    match_totals,
)
from takeiteasy.game import GameState
from takeiteasy.league import League


def test_sequences_are_reproducible_and_distinct():
    first = make_sequences(20, seed=3)
    second = make_sequences(20, seed=3)
    assert first == second
    assert len(set(first)) == 20
    for sequence in first:
        assert len(sequence) == 19
        assert len(set(sequence)) == 19


def test_run_benchmark_is_deterministic_for_a_seeded_agent():
    sequences = make_sequences(10, seed=1)
    first = run_benchmark(RandomAgent(seed=4), sequences)
    second = run_benchmark(RandomAgent(seed=4), sequences)
    assert np.array_equal(first.scores, second.scores)


def test_benchmark_scores_match_direct_play():
    sequences = make_sequences(5, seed=2)
    result = run_benchmark(GreedyAgent(), sequences, name="greedy")
    expected = []
    for sequence in sequences:
        state = GameState.new(draw_sequence=sequence)
        agent = GreedyAgent()
        while not state.done:
            state.place(int(agent.act(state)))
        expected.append(state.score())
    assert np.array_equal(result.scores, np.array(expected))
    assert result.name == "greedy"


def test_confidence_interval_brackets_the_mean():
    scores = np.arange(100, dtype=np.int64)
    low, high = confidence_interval(scores)
    assert low < scores.mean() < high
    # Tighter for a narrower spread.
    tight = confidence_interval(np.full(100, 50.0))
    assert tight[0] == pytest.approx(tight[1])


def test_confidence_interval_widens_with_spread():
    low_spread = confidence_interval(np.array([49.0, 51.0] * 100))
    high_spread = confidence_interval(np.array([0.0, 100.0] * 100))
    assert (high_spread[1] - high_spread[0]) > (low_spread[1] - low_spread[0])


def test_head_to_head_counts_wins_losses_ties():
    first = BenchmarkResult("a", np.array([10, 20, 30, 40]), 1.0)
    second = BenchmarkResult("b", np.array([5, 20, 25, 50]), 1.0)
    stats = head_to_head(first, second)
    assert stats["wins"] == pytest.approx(0.5)
    assert stats["ties"] == pytest.approx(0.25)
    assert stats["losses"] == pytest.approx(0.25)
    assert stats["mean_diff"] == pytest.approx(0.0)


def test_head_to_head_requires_matching_lengths():
    with pytest.raises(ValueError):
        head_to_head(
            BenchmarkResult("a", np.array([1, 2]), 1.0),
            BenchmarkResult("b", np.array([1]), 1.0),
        )


def test_summary_contains_points_per_round_column():
    result = BenchmarkResult("x", np.array([1, 2, 3]), 1.0)
    table = summary([result])
    assert "points/round" in table
    assert "| x | 2.00 |" in table


def test_match_totals_group_and_sum():
    totals = match_totals(np.arange(12.0), rounds=4)
    assert np.array_equal(totals, [0 + 1 + 2 + 3, 4 + 5 + 6 + 7, 8 + 9 + 10 + 11])


def test_match_totals_drops_trailing_and_validates_rounds():
    assert match_totals(np.arange(10.0), rounds=4).size == 2
    with pytest.raises(ValueError):
        match_totals(np.arange(8.0), rounds=0)
    with pytest.raises(ValueError):
        match_totals(np.array([1.0, 2.0]), rounds=4)


def test_match_head_to_head_is_per_match():
    # a wins the first match, b wins the second.
    first = BenchmarkResult("a", np.array([10, 10, 10, 10, 20, 20, 20, 20]), 1.0)
    second = BenchmarkResult("b", np.array([5, 5, 5, 5, 25, 25, 25, 25]), 1.0)
    stats = match_head_to_head(first, second, rounds=4)
    assert stats["matches"] == 2
    assert stats["wins"] == pytest.approx(0.5)
    assert stats["losses"] == pytest.approx(0.5)
    assert stats["ties"] == pytest.approx(0.0)
    assert stats["mean_margin"] == pytest.approx(0.0)


def test_match_head_to_head_requires_matching_lengths():
    with pytest.raises(ValueError):
        match_head_to_head(
            BenchmarkResult("a", np.arange(8.0), 1.0),
            BenchmarkResult("b", np.arange(4.0), 1.0),
        )


def test_match_stats_report_consistency_fields():
    stats = match_stats(BenchmarkResult("a", np.arange(8.0), 1.0), rounds=4)
    assert isinstance(stats, MatchStats)
    assert stats.matches == 2
    row = stats.as_row()
    assert {"match_mean", "match_std", "match_p10", "match_worst"} <= set(row)
    table = match_summary([stats])
    assert "match mean" in table and "worst" in table


def test_expected_score_symmetry():
    assert expected_score(1200, 1200) == pytest.approx(0.5)
    assert expected_score(1600, 1200) + expected_score(1200, 1600) == pytest.approx(1.0)
    assert expected_score(1600, 1200) > 0.9


def test_elo_moves_toward_the_winner():
    table = EloTable()
    table.register("a")
    table.register("b")
    table.update("a", "b", score=1.0, games=100)
    leaderboard = table.leaderboard()
    assert leaderboard[0][0] == "a"
    assert leaderboard[0][1] > 1200 > leaderboard[1][1]


def test_elo_ignores_draws_at_equal_rating():
    table = EloTable()
    table.register("a")
    table.register("b")
    before = dict(table.ratings)
    table.update("a", "b", score=0.5, games=50)
    assert table.ratings == before


def test_elo_rejects_bad_input():
    table = EloTable()
    table.register("a")
    table.register("b")
    with pytest.raises(ValueError):
        table.update("a", "b", score=1.5)
    with pytest.raises(ValueError):
        table.update("a", "b", score=0.5, games=0)


def test_elo_roundtrip_json(tmp_path):
    table = EloTable()
    table.register("a", 1300.0)
    table.register("b", 1100.0)
    path = tmp_path / "elo.json"
    table.save(path)
    loaded = EloTable.load(path)
    assert loaded.ratings == table.ratings
    assert loaded.games == table.games


def test_league_ranks_stronger_agent_first():
    league = League(episodes=60, seed=5)
    result = league.run({"random": RandomAgent(seed=0), "greedy": GreedyAgent()})
    ranking = result.ranking()
    assert ranking[0][0] == "greedy"
    assert ranking[0][1] > ranking[1][1]
    assert "points/round" in result.summary()


def test_league_promotion_compares_shared_sequences():
    league = League(episodes=60, seed=7)
    assert league.promote(GreedyAgent(), RandomAgent(), name="good") is True
    assert league.promote(RandomAgent(seed=1), GreedyAgent(), name="bad") is False
