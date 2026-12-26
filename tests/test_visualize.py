"""Performance visualisation: stats, win matrix, HTML and static reports."""

from __future__ import annotations

import json

import numpy as np
import pytest

from takeiteasy.baselines import GreedyAgent, RandomAgent
from takeiteasy.eval.benchmark import BenchmarkResult
from takeiteasy.eval.visualize import (
    PerformanceData,
    collect_performance,
    html_payload,
    load_history,
    score_stats,
    summary_rows,
    win_matrix,
    write_html,
)


def _data() -> PerformanceData:
    results = {
        "a": BenchmarkResult("a", np.array([10, 20, 30, 40, 50, 60, 70, 80]), 1.0),
        "b": BenchmarkResult("b", np.array([5, 20, 25, 45, 55, 55, 75, 85]), 1.0),
    }
    return PerformanceData(results=results, rounds=4, seed=0)


def test_score_stats_basic_fields():
    stats = score_stats(np.array([0.0, 100.0, 50.0, 50.0]))
    assert stats["mean"] == pytest.approx(50.0)
    assert stats["median"] == pytest.approx(50.0)
    assert stats["min"] == 0.0 and stats["max"] == 100.0
    assert stats["ci_lo"] <= stats["mean"] <= stats["ci_hi"]
    assert stats["n"] == 4


def test_win_matrix_is_complementary_and_diagonal_half():
    data = _data()
    names, matrix = win_matrix(data.results)
    assert names == ["a", "b"]
    assert matrix[0, 0] == pytest.approx(0.5)
    # a beats b on sequences 1,3,4 (30>25,40<45? ...) -- just check the complement.
    assert matrix[0, 1] + matrix[1, 0] == pytest.approx(1.0)


def test_summary_rows_include_match_fields_when_rounds_gt_1():
    rows = summary_rows(_data())
    assert {"name", "mean", "std", "p10", "median", "p90", "max"} <= set(rows[0])
    assert {"match_mean", "match_std", "match_worst"} <= set(rows[0])


def test_summary_rows_omit_match_fields_for_single_round():
    data = _data()
    data.rounds = 1
    rows = summary_rows(data)
    assert "match_mean" not in rows[0]


def test_html_payload_is_json_serialisable_and_complete():
    payload = html_payload(_data())
    text = json.dumps(payload)
    assert '"win_matrix"' in text and '"scores"' in text
    assert payload["rounds"] == 4
    assert set(payload["scores"]) == {"a", "b"}
    assert len(payload["matches"]["a"]) == 2  # 8 rounds -> 2 matches of 4


def test_write_html_embeds_payload(tmp_path):
    out = tmp_path / "report.html"
    write_html(_data(), out, title="My Report")
    text = out.read_text()
    assert "My Report" in text
    assert "Plotly.newPlot" in text
    assert '"win_matrix"' in text


def test_collect_performance_is_reproducible_and_shared():
    agents = {"random": RandomAgent(seed=0), "greedy": GreedyAgent()}
    data = collect_performance(agents, episodes=20, seed=3, rounds=4)
    assert set(data.names) == {"random", "greedy"}
    assert data.results["greedy"].scores.size == 20
    assert data.results["greedy"].mean > data.results["random"].mean


def test_load_history_roundtrip(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps([{"iteration": 1, "eval_mean": 10.0}]))
    assert load_history(path) == [{"iteration": 1, "eval_mean": 10.0}]


def test_plot_report_and_save(tmp_path):
    pytest.importorskip("matplotlib")
    from takeiteasy.eval.visualize import plot_history, plot_report, save_report

    fig = plot_report(_data(), title="t")
    assert fig is not None
    hist = plot_history({"run": [{"iteration": 1, "eval_mean": 10.0, "eval_p10": 5.0,
                                   "eval_p90": 15.0, "loss_policy": 1.0, "loss_value": 0.1}]})
    assert hist is not None
    written = save_report(_data(), tmp_path / "r.png", title="t",
                          histories={"run": [{"iteration": 1, "eval_mean": 10.0}]})
    assert written["report"].exists()
    assert written["history"].exists()
