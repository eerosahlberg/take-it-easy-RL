"""Match-level evaluation: who *wins*, not just who averages more.

The standard game is played as a sequence of rounds and the match is decided by
the **sum** over rounds.  Because the draws differ from round to round, a policy
can score a higher *mean* yet still lose matches: the winner is whoever is more
consistent on the rounds that are actually dealt.  Two facts make match play the
right lens:

* every player sees the **same** draw stream, so two agents are compared on
  *identical* sequences and the match margin is a paired difference;
* the per-round score is heavy-tailed (std ~25 on a mean ~130), so the mean alone
  hides the tail that decides close matches.

This module turns per-sequence :class:`~takeiteasy.eval.benchmark.BenchmarkResult`
scores into per-match totals and reports the win rate, the margin and the
*consistency* of each agent (match-level spread and worst match).  ``--rounds 1``
recovers the plain per-round comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .benchmark import BenchmarkResult

__all__ = [
    "MatchStats",
    "match_totals",
    "match_stats",
    "match_head_to_head",
    "match_summary",
]


def match_totals(scores, rounds: int = 4) -> np.ndarray:
    """Sum ``scores`` into consecutive groups of ``rounds`` (trailing ones dropped)."""
    scores = np.asarray(scores, dtype=np.float64)
    rounds = int(rounds)
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    usable = (scores.size // rounds) * rounds
    if usable == 0:
        raise ValueError(f"{scores.size} scores cannot form a match of {rounds} rounds")
    return scores[:usable].reshape(-1, rounds).sum(axis=1)


@dataclass
class MatchStats:
    """Per-match statistics of one agent on a fixed sequence set."""

    name: str
    rounds: int
    totals: np.ndarray

    @property
    def matches(self) -> int:
        return int(self.totals.size)

    @property
    def mean(self) -> float:
        return float(self.totals.mean())

    @property
    def std(self) -> float:
        return float(self.totals.std())

    @property
    def worst(self) -> float:
        return float(self.totals.min())

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.totals, q))

    def as_row(self) -> dict[str, float]:
        return {
            "name": self.name,
            "rounds": self.rounds,
            "matches": self.matches,
            "match_mean": self.mean,
            "match_std": self.std,
            "match_p10": self.percentile(10),
            "match_worst": self.worst,
        }


def match_stats(result: BenchmarkResult, rounds: int = 4) -> MatchStats:
    """Match-level statistics for a benchmarked agent."""
    totals = match_totals(result.scores, rounds)
    return MatchStats(name=result.name, rounds=int(rounds), totals=totals)


def match_head_to_head(
    first: BenchmarkResult,
    second: BenchmarkResult,
    rounds: int = 4,
) -> dict[str, float]:
    """Win/loss/tie rates and margin for ``first`` vs ``second`` over matches.

    Both results must be measured on the **same** sequences (i.e. the same draw
    stream), which is how :func:`~takeiteasy.eval.benchmark.run_benchmark` is used.
    """
    a = match_totals(first.scores, rounds)
    b = match_totals(second.scores, rounds)
    if a.size != b.size:
        raise ValueError("results must cover the same sequences")
    diff = a - b
    return {
        "rounds": float(rounds),
        "matches": float(a.size),
        "mean_rounds_a": float(first.mean),
        "mean_rounds_b": float(second.mean),
        "mean_match_a": float(a.mean()),
        "mean_match_b": float(b.mean()),
        "wins": float((diff > 0).mean()),
        "losses": float((diff < 0).mean()),
        "ties": float((diff == 0).mean()),
        "mean_margin": float(diff.mean()),
        "worst_margin": float(diff.min()),
        "p10_margin": float(np.percentile(diff, 10)),
    }


def match_summary(results: list[MatchStats]) -> str:
    """Markdown table of match-level statistics."""
    header = "| agent | rounds | matches | match mean | match std | p10 | worst |"
    lines = [header, "|" + "---|" * 7]
    for stats in results:
        row = stats.as_row()
        lines.append(
            f"| {row['name']} | {row['rounds']:.0f} | {row['matches']:.0f} | "
            f"{row['match_mean']:.2f} | {row['match_std']:.2f} | "
            f"{row['match_p10']:.0f} | {row['match_worst']:.0f} |"
        )
    return "\n".join(lines)
