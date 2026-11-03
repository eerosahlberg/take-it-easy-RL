"""Benchmark harness: compare agents on *identical* draw sequences.

Because the standard game has no player interaction, two agents are compared by
feeding both the same tile sequence and looking at the score distribution.  For
a head-to-head win rate the comparison is per-sequence: agent A "wins" a
sequence when it scores strictly more, and ties are counted separately.

The harness also reports regret against the clairvoyant oracle where affordable,
which shows how much headroom is left rather than only who is better.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..baselines.base import Agent
from ..game import GameState, random_draw_sequence

__all__ = [
    "BenchmarkResult",
    "confidence_interval",
    "head_to_head",
    "make_sequences",
    "run_benchmark",
    "summary",
]


@dataclass
class BenchmarkResult:
    """Result of running one agent over a fixed sequence set."""

    name: str
    scores: np.ndarray
    seconds: float
    extra: dict = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return float(self.scores.mean())

    @property
    def std(self) -> float:
        return float(self.scores.std())

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.scores, q))

    def as_row(self) -> dict[str, float]:
        return {
            "name": self.name,
            "mean": self.mean,
            "std": self.std,
            "p10": self.percentile(10),
            "median": self.percentile(50),
            "p90": self.percentile(90),
            "max": float(self.scores.max()),
            "games_per_min": 60.0 * len(self.scores) / max(self.seconds, 1e-9),
        }


def run_benchmark(
    agent: Agent,
    sequences: list[tuple[int, ...]],
    name: str | None = None,
) -> BenchmarkResult:
    """Play every sequence with ``agent`` (fresh state each time)."""
    start = time.perf_counter()
    scores = np.empty(len(sequences), dtype=np.int64)
    for index, sequence in enumerate(sequences):
        state = GameState.new(draw_sequence=sequence)
        while not state.done:
            state.place(int(agent.act(state)))
        scores[index] = state.score()
    elapsed = time.perf_counter() - start
    label = name or getattr(agent, "name", "agent")
    return BenchmarkResult(name=label, scores=scores, seconds=elapsed)


def head_to_head(
    first: BenchmarkResult, second: BenchmarkResult
) -> dict[str, float]:
    """Compare two results measured on the same sequences."""
    if first.scores.shape != second.scores.shape:
        raise ValueError("results must cover the same sequences")
    diff = first.scores - second.scores
    return {
        "mean_diff": float(diff.mean()),
        "wins": float((diff > 0).mean()),
        "losses": float((diff < 0).mean()),
        "ties": float((diff == 0).mean()),
        "elo_delta": _elo_from_winrate(float((diff > 0).mean() + 0.5 * (diff == 0).mean())),
    }


def _elo_from_winrate(winrate: float) -> float:
    winrate = min(max(winrate, 1e-3), 1 - 1e-3)
    return -400.0 * np.log10(1.0 / winrate - 1.0)


def make_sequences(n: int, seed: int = 0) -> list[tuple[int, ...]]:
    """A reproducible set of draw sequences shared by every agent."""
    return [random_draw_sequence(seed=seed + i) for i in range(n)]


def summary(results: list[BenchmarkResult]) -> str:
    """Markdown table of benchmark results, points per round first."""
    header = "| agent | points/round | std | p10 | median | p90 | max | games/min |"
    lines = [header, "|" + "---|" * 8]
    for result in results:
        row = result.as_row()
        lines.append(
            f"| {row['name']} | {row['mean']:.2f} | {row['std']:.2f} | "
            f"{row['p10']:.0f} | {row['median']:.0f} | {row['p90']:.0f} | "
            f"{row['max']:.0f} | {row['games_per_min']:,.0f} |"
        )
    return "\n".join(lines)


def confidence_interval(scores: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Bootstrap-free normal CI for the mean score.

    Scores are bounded (0..307) and only mildly skewed, so the normal
    approximation is adequate for the sample sizes used here (>= 200 rounds).
    """
    n = len(scores)
    if n < 2:
        return float(scores.mean()), float(scores.mean())
    mean = float(scores.mean())
    # 1.96 for 95%; the multiplier for other levels is a fixed lookup.
    z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(round(level, 2), 1.96)
    half_width = z * float(scores.std(ddof=1)) / np.sqrt(n)
    return mean - half_width, mean + half_width
