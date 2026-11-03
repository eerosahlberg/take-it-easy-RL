"""Shared-draw league: round-robin competition between agents.

The standard game is multiplayer solitaire, so "playing against each other"
means every agent faces the *same* draw sequence and the scores are compared.
:class:`League` runs that comparison for a roster of agents, updates Elo ratings
and can be used to promote checkpoints during training.
"""

from __future__ import annotations

import itertools

from .baselines.base import Agent
from .eval.benchmark import BenchmarkResult, head_to_head, make_sequences, run_benchmark, summary
from .eval.elo import EloTable

__all__ = ["League", "LeagueRound"]


class LeagueRound:
    """Results of one round-robin over a shared sequence set."""

    def __init__(self, results: dict[str, BenchmarkResult], elo: EloTable):
        self.results = results
        self.elo = elo

    def ranking(self) -> list[tuple[str, float]]:
        """Agents ordered by mean score."""
        return sorted(
            ((name, result.mean) for name, result in self.results.items()),
            key=lambda row: -row[1],
        )

    def summary(self) -> str:
        return summary(list(self.results.values()))

    def pairwise(self) -> str:
        """Markdown table of every unordered pairing."""
        names = list(self.results)
        lines = ["| first | second | mean diff | win rate | elo delta |", "|---|---|---|---|---|"]
        for first, second in itertools.combinations(names, 2):
            stats = head_to_head(self.results[first], self.results[second])
            lines.append(
                f"| {first} | {second} | {stats['mean_diff']:+.2f} | "
                f"{stats['wins']:.1%} | {stats['elo_delta']:+.0f} |"
            )
        return "\n".join(lines)


class League:
    """Round-robin over a roster of agents on shared draw sequences."""

    def __init__(self, episodes: int = 500, seed: int = 0, k: float = 24.0):
        self.episodes = episodes
        self.seed = seed
        self.elo = EloTable(k=k)
        self.sequences = make_sequences(episodes, seed=seed)

    def run(self, agents: dict[str, Agent], reseed: bool = False) -> LeagueRound:
        """Benchmark every agent on the same sequences, then update Elo."""
        if reseed:
            self.sequences = make_sequences(self.episodes, seed=self.seed + 1)
            self.seed += 1
        results: dict[str, BenchmarkResult] = {}
        for name, agent in agents.items():
            results[name] = run_benchmark(agent, self.sequences, name=name)
            self.elo.register(name)
        for first, second in itertools.combinations(results, 2):
            stats = head_to_head(results[first], results[second])
            score = stats["wins"] + 0.5 * stats["ties"]
            self.elo.update(first, second, score, games=self.episodes)
        return LeagueRound(results, self.elo)

    def promote(self, challenger: Agent, incumbent: Agent, name: str = "candidate") -> bool:
        """Does ``challenger`` beat ``incumbent`` over the shared sequences?"""
        first = run_benchmark(challenger, self.sequences, name="challenger")
        second = run_benchmark(incumbent, self.sequences, name="incumbent")
        stats = head_to_head(first, second)
        promoted = stats["wins"] > stats["losses"]
        self.elo.register(name)
        self.elo.register("incumbent")
        self.elo.update(name, "incumbent", stats["wins"] + 0.5 * stats["ties"], self.episodes)
        return promoted


def mean_score(agent: Agent, sequences, name: str | None = None) -> float:
    """Convenience helper for quick one-agent measurements."""
    return run_benchmark(agent, sequences, name=name).mean


__all__ += ["mean_score"]
