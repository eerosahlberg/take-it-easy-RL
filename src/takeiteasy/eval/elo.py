"""Elo ratings for the shared-draw league.

Agents are paired on identical draw sequences (see
:mod:`takeiteasy.eval.benchmark`), so a "match" is a sequence on which one agent
scores strictly higher.  Ties count as half a win, which is standard for Elo.

The scale is conventional: a 400-point gap means the stronger agent wins about
91% of sequences.  Since scores are noisy (standard deviation around 25 points),
many sequences are needed per pairing; :meth:`EloTable.update` accepts the full
observed win rate directly and the league runner averages over enough games to
keep the rating stable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["EloTable", "expected_score", "win_probability"]


def expected_score(rating_a: float, rating_b: float) -> float:
    """Probability that A scores a point against B under the Elo model."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def win_probability(rating_a: float, rating_b: float) -> float:
    """Alias of :func:`expected_score` with a more descriptive name."""
    return expected_score(rating_a, rating_b)


@dataclass
class EloTable:
    """Mutable Elo ratings keyed by agent name."""

    k: float = 24.0
    ratings: dict[str, float] = field(default_factory=dict)
    games: dict[str, int] = field(default_factory=dict)

    def rating(self, name: str, default: float = 1200.0) -> float:
        return self.ratings.setdefault(name, default)

    def update(self, agent: str, opponent: str, score: float, games: int = 1) -> None:
        """Update both ratings after ``games`` sequences with win rate ``score``.

        A batch of ``games`` results is equivalent to that many single-game
        updates, so the effective step is scaled by ``sqrt(games)`` rather than
        ``games``: independent evidence grows in precision like the square root,
        and a linear scale would swing ratings wildly on long matches.
        """
        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be a win rate in [0, 1]")
        if games < 1:
            raise ValueError("games must be positive")
        rating_a = self.rating(agent)
        rating_b = self.rating(opponent)
        expected = expected_score(rating_a, rating_b)
        step = self.k * math.sqrt(games)
        delta = step * (score - expected)
        self.ratings[agent] = rating_a + delta
        self.ratings[opponent] = rating_b - delta
        self.games[agent] = self.games.get(agent, 0) + games
        self.games[opponent] = self.games.get(opponent, 0) + games

    def register(self, name: str, rating: float = 1200.0) -> None:
        self.ratings.setdefault(name, rating)
        self.games.setdefault(name, 0)

    def leaderboard(self) -> list[tuple[str, float, int]]:
        """``(name, rating, games)`` sorted strongest first."""
        return sorted(
            ((name, rating, self.games.get(name, 0)) for name, rating in self.ratings.items()),
            key=lambda row: -row[1],
        )

    def to_json(self) -> str:
        return json.dumps({"ratings": self.ratings, "games": self.games}, indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: str | Path, k: float = 24.0) -> EloTable:
        payload = json.loads(Path(path).read_text())
        return cls(k=k, ratings=dict(payload["ratings"]), games=dict(payload["games"]))

    def table(self) -> str:
        """Markdown leaderboard."""
        lines = ["| rank | agent | elo | games |", "|---|---|---|---|"]
        for rank, (name, rating, games) in enumerate(self.leaderboard(), start=1):
            lines.append(f"| {rank} | {name} | {rating:.0f} | {games} |")
        return "\n".join(lines)
