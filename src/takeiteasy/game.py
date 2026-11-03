"""Game state and rules for a single round of *Take It Easy*.

A round is 19 placements.  A caller draws a tile uniformly at random from the
27-tile bag and **every** player must place a copy of that tile somewhere on
their own board.  There is no interaction between boards, so a round is a
single-agent sequential decision problem with chance; when agents compete, all
of them receive the identical draw stream (see :mod:`takeiteasy.league`).

Because the bag composition is public (everybody can see which of the 27 tiles
has been drawn), the game is one of *perfect information with an unknown draw
order*: a policy may condition on the exact set of tiles that can still appear.
That property is what makes near-optimal play tractable and it is encoded in
:meth:`GameState.observation`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .board import EMPTY, N_CELLS, N_LINES
from .scoring import ScoreTracker, score_lines
from .tiles import N_TILES, N_TILES_PER_ROUND

__all__ = [
    "GameState",
    "random_draw_sequence",
    "N_TILES_PER_ROUND",
]


def random_draw_sequence(
    seed: int | None = None, rng: np.random.Generator | None = None
) -> tuple[int, ...]:
    """A uniformly random, duplicate-free sequence of 19 tile indices."""
    if rng is None:
        rng = np.random.default_rng(seed)
    return tuple(int(t) for t in rng.permutation(N_TILES)[:N_TILES_PER_ROUND])


def _clone_rng(rng: np.random.Generator) -> np.random.Generator:
    """Copy a generator so that the clone's draws do not affect the original."""
    clone = np.random.Generator(np.random.PCG64())
    clone.bit_generator.state = rng.bit_generator.state
    return clone


class GameState:
    """Mutable state of one player's board during a round.

    ``cells[c]`` is the tile index on cell ``c`` or :data:`~takeiteasy.board.EMPTY`.
    ``in_bag[t]`` is True while tile ``t`` has not been drawn yet; the tile that
    has just been drawn is removed from the bag and exposed as ``current``.
    """

    __slots__ = (
        "_rng",
        "_sequence",
        "_tracker",
        "cells",
        "current",
        "draws",
        "in_bag",
        "placements_left",
    )

    # ------------------------------------------------------------------ setup
    def __init__(self) -> None:
        self.cells = np.full(N_CELLS, EMPTY, dtype=np.int64)
        self.in_bag = np.ones(N_TILES, dtype=bool)
        self.current: int | None = None
        self.placements_left = N_TILES_PER_ROUND
        self.draws: list[int] = []
        self._tracker = ScoreTracker()
        self._rng: np.random.Generator | None = None
        self._sequence: tuple[int, ...] | None = None

    @classmethod
    def new(
        cls,
        seed: int | None = None,
        draw_sequence: Sequence[int] | None = None,
        rng: np.random.Generator | None = None,
    ) -> GameState:
        """Start a fresh round.

        Pass either an explicit ``draw_sequence`` (used by the benchmark and by
        the shared-draw league so every agent faces the same tiles) or a
        ``seed``/``rng`` from which the sequence is generated.
        """
        state = cls()
        if draw_sequence is not None:
            sequence = tuple(int(t) for t in draw_sequence)
            if len(sequence) != N_TILES_PER_ROUND:
                raise ValueError(f"draw_sequence must have {N_TILES_PER_ROUND} entries")
            if len(set(sequence)) != len(sequence):
                raise ValueError("draw_sequence must not repeat a tile")
            if any(not 0 <= t < N_TILES for t in sequence):
                raise ValueError("draw_sequence contains an out-of-range tile index")
            state._sequence = sequence
        else:
            state._rng = rng if rng is not None else np.random.default_rng(seed)
        state._draw()
        return state

    # ------------------------------------------------------------- draw logic
    def _draw(self) -> None:
        """Expose the next tile as ``current`` (removing it from the bag)."""
        if self.placements_left <= 0:
            self.current = None
            return
        if self._sequence is not None:
            tile = self._sequence[len(self.draws)]
        else:
            available = np.flatnonzero(self.in_bag)
            tile = int(available[self._rng.integers(available.size)])  # type: ignore[union-attr]
        self.in_bag[tile] = False
        self.current = tile
        self.draws.append(tile)

    # -------------------------------------------------------------- queries
    @property
    def done(self) -> bool:
        return self.placements_left == 0

    @property
    def empty_cells(self) -> np.ndarray:
        return np.flatnonzero(self.cells == EMPTY)

    def legal_actions(self) -> np.ndarray:
        """Boolean mask of playable cells; empty when the round is over."""
        mask = self.cells == EMPTY
        if self.current is None:
            mask[:] = False
        return mask

    def remaining_tiles(self) -> np.ndarray:
        """Tiles that can still be drawn (the current tile is already removed)."""
        return self.in_bag.copy()

    def line_masks(self) -> np.ndarray:
        return self._tracker.masks.copy()

    def score(self) -> int:
        """Final score; only meaningful once all 19 tiles are placed."""
        return int(score_lines(self.cells).sum())

    def optimistic_score(self) -> int:
        """Upper bound on the score of any completion of this partial board."""
        return self._tracker.optimistic_total()

    def score_breakdown(self) -> np.ndarray:
        return score_lines(self.cells)

    # ------------------------------------------------------------- mutation
    def place(self, cell: int) -> None:
        """Place the current tile on ``cell`` and draw the next tile."""
        cell = int(cell)
        if self.current is None:
            raise ValueError("no tile to place")
        if not 0 <= cell < N_CELLS:
            raise ValueError(f"cell {cell} out of range")
        if self.cells[cell] != EMPTY:
            raise ValueError(f"cell {cell} is already occupied")
        self._tracker.place(cell, self.current)
        self.cells[cell] = self.current
        self.placements_left -= 1
        self._draw()

    def copy(self) -> GameState:
        other = GameState.__new__(GameState)
        other.cells = self.cells.copy()
        other.in_bag = self.in_bag.copy()
        other.current = self.current
        other.placements_left = self.placements_left
        other.draws = list(self.draws)
        other._tracker = self._tracker.copy()
        # The generator must be cloned, not shared: otherwise advancing the copy
        # would silently change the original's future draws.
        other._rng = None if self._rng is None else _clone_rng(self._rng)
        other._sequence = self._sequence
        return other

    # ------------------------------------------------------------ encodings
    def key(self) -> tuple[tuple[int, ...], int, int]:
        """Hashable state identifier used by memoised search.

        Two states with the same board, the same tile in hand and the same
        remaining bag are interchangeable: the future draw distribution is
        identical (uniform over the bag, in any order).
        """
        return (
            tuple(int(c) for c in self.cells),
            -1 if self.current is None else int(self.current),
            int(np.packbits(self.in_bag).tobytes().hex(), 16),
        )

    def observation(self) -> np.ndarray:
        """Flat float32 feature vector describing the state for a policy net."""
        board = np.zeros((N_CELLS, N_TILES + 1), dtype=np.float32)
        board[np.arange(N_CELLS), self.cells + 1] = 1.0
        masks = self._tracker.masks
        mask_feats = np.zeros((N_LINES, 4), dtype=np.float32)
        for k in range(3):
            mask_feats[:, k] = (masks >> k) & 1
        mask_feats[:, 3] = (masks == 0).astype(np.float32)
        current = np.zeros(N_TILES, dtype=np.float32)
        if self.current is not None:
            current[self.current] = 1.0
        remaining = self.in_bag.astype(np.float32)
        left = np.array([self.placements_left / N_TILES_PER_ROUND], dtype=np.float32)
        return np.concatenate(
            [board.ravel(), mask_feats.ravel(), remaining, current, left]
        ).astype(np.float32)

    @staticmethod
    def observation_size() -> int:
        return N_CELLS * (N_TILES + 1) + N_LINES * 4 + N_TILES + N_TILES + 1

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        from .render import render_board

        return render_board(self.cells, current=self.current)
