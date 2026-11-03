"""Vectorised batch simulation of many *Take It Easy* rounds at once.

Self-play needs hundreds of thousands of rounds, so the per-game Python loop is
replaced by numpy operations over a batch of ``n`` independent games:

* ``boards``  ``(n, 19)`` int64, tile index per cell or :data:`EMPTY`
* ``bag``     ``(n, 27)`` bool, True while the tile is still in the bag
* ``hand``    ``(n,)`` int64, tile just drawn
* ``left``    ``(n,)`` int64, placements still to make

Every method advances all games simultaneously, so the cost per game drops by
roughly the batch size.  :meth:`BatchGame.observation` produces exactly the same
feature vector as :meth:`takeiteasy.game.GameState.observation`, which is tested
against the scalar implementation.
"""

from __future__ import annotations

import numpy as np

from .board import EMPTY, LINE_CELLS, N_CELLS, N_LINES
from .tiles import N_TILES, N_TILES_PER_ROUND, TILE_ARRAY, VALUE_SETS

__all__ = [
    "BatchGame",
    "line_masks_batch",
    "scores_batch",
    "optimistic_scores_batch",
    "observation_from_parts",
]

#: Padded ``(15, 5)`` cell-index table; unused slots repeat a real index.
_LINE_IDX = np.zeros((N_LINES, 5), dtype=np.int64)
_LINE_PAD = np.zeros((N_LINES, 5), dtype=bool)
for _line, _cells in enumerate(LINE_CELLS):
    _LINE_IDX[_line, : len(_cells)] = _cells
    _LINE_PAD[_line, len(_cells) :] = True

#: ``(15,)`` direction of each line.
_LINE_DIRECTION = np.array([line // 5 for line in range(N_LINES)], dtype=np.int64)
#: ``(15,)`` number of cells on each line.
_LINE_LEN = np.array([len(cells) for cells in LINE_CELLS], dtype=np.int64)
#: ``(15,)`` highest stripe value each direction can take.
_LINE_MAX = np.array(
    [max(VALUE_SETS[line // 5]) for line in range(N_LINES)], dtype=np.int64
)

#: ``_LINE_TILE_VALUE[line, tile]`` -> stripe value of the tile on that line.
_LINE_TILE_VALUE = np.stack(
    [TILE_ARRAY[:, line // 5] for line in range(N_LINES)], axis=0
).astype(np.int64)

#: ``_LINE_CANDIDATE_VALUE[line, k]`` -> k-th candidate value of that line.
_LINE_CANDIDATE_VALUE = np.array(
    [VALUE_SETS[line // 5] for line in range(N_LINES)], dtype=np.int64
)


def line_masks_batch(boards: np.ndarray) -> np.ndarray:
    """Feasibility masks ``(n, 15)`` of a batch of boards.

    Bit ``k`` is set while every placed tile on the line shows
    ``VALUE_SETS[direction][k]``.  Empty cells (and padding slots, since line
    lengths vary) are ignored, so an empty board has all bits set.

    Fully vectorised: one gather over all ``15 x 5`` line slots at once, then a
    reduction along the slot axis.  This runs for every observation, so the
    inner Python loop it replaces was the dominant cost in self-play.
    """
    boards = np.asarray(boards, dtype=np.int64)
    n = boards.shape[0]
    # (n, 15, 5): tile index in every line slot (duplicated index in padding).
    tiles = boards[:, _LINE_IDX]  # type: ignore[index]
    # Stripe value of each tile on its line's direction.
    stripe = _LINE_TILE_VALUE[np.arange(N_LINES)[None, :, None], tiles]
    ignore = _LINE_PAD[None, :, :] | (tiles == EMPTY)
    masks = np.zeros((n, N_LINES), dtype=np.int64)
    for k in range(3):
        target = _LINE_CANDIDATE_VALUE[:, k][None, :, None]
        agrees = (stripe == target) | ignore
        masks |= agrees.all(axis=2).astype(np.int64) << k
    return masks


def scores_batch(boards: np.ndarray) -> np.ndarray:
    """Final score of each board ``(n,)``; only fully filled lines can score."""
    boards = np.asarray(boards, dtype=np.int64)
    masks = line_masks_batch(boards)
    filled = boards != EMPTY
    line_filled = np.stack(
        [filled[:, list(cells)].all(axis=1) for cells in LINE_CELLS], axis=1
    )
    # Exactly one bit set and the line is complete.
    single = (masks != 0) & ((masks & (masks - 1)) == 0)
    bit = np.where(single, np.log2(np.maximum(masks, 1)), 0).astype(np.int64)
    values = np.zeros_like(masks)
    for line in range(N_LINES):
        direction = int(_LINE_DIRECTION[line])
        values[:, line] = np.array(VALUE_SETS[direction], dtype=np.int64)[bit[:, line]]
    per_line = np.where(single & line_filled, values * _LINE_LEN[None, :], 0)
    return per_line.sum(axis=1)


def optimistic_scores_batch(boards: np.ndarray) -> np.ndarray:
    """Upper bound on the final score, matching :func:`takeiteasy.scoring.partial_score`.

    A broken line scores zero; every other line is credited with the **best
    value still feasible** for it (not the direction maximum), which keeps the
    bound tight and identical to the scalar implementation.
    """
    masks = line_masks_batch(boards)
    # best masked-feasible value per line: max over k of (bit k ? value_k : 0)
    feasible_value = np.where(
        ((masks[:, :, None] >> np.arange(3)[None, None, :]) & 1).astype(bool),
        _LINE_CANDIDATE_VALUE[None, :, :],
        0,
    ).max(axis=2)
    return (feasible_value * _LINE_LEN[None, :]).sum(axis=1)


def observation_from_parts(
    boards: np.ndarray, bag: np.ndarray, hand: np.ndarray, left: np.ndarray
) -> np.ndarray:
    """Build the network observation from raw arrays.

    Layout (identical to :meth:`takeiteasy.game.GameState.observation`):

    ``19 x 28`` board one-hot (tile index + 1, with slot 0 for empty),
    ``15 x 4`` line feasibility bits, ``27`` bag bits, ``27`` hand one-hot,
    ``1`` fraction of placements left.
    """
    boards = np.asarray(boards, dtype=np.int64)
    bag = np.asarray(bag, dtype=bool)
    hand = np.asarray(hand, dtype=np.int64)
    left = np.asarray(left, dtype=np.int64)
    n = boards.shape[0]
    rows = np.arange(n)

    board = np.zeros((n, N_CELLS, N_TILES + 1), dtype=np.float32)
    board[rows[:, None], np.arange(N_CELLS)[None, :], boards + 1] = 1.0

    masks = line_masks_batch(boards)
    mask_feats = np.zeros((n, N_LINES, 4), dtype=np.float32)
    for k in range(3):
        mask_feats[:, :, k] = (masks >> k) & 1
    mask_feats[:, :, 3] = (masks == 0).astype(np.float32)

    hand_one_hot = np.zeros((n, N_TILES), dtype=np.float32)
    hand_one_hot[rows, np.clip(hand, 0, N_TILES - 1)] = 1.0
    left_feature = (left.astype(np.float32) / N_TILES_PER_ROUND)[:, None]
    return np.concatenate(
        [
            board.reshape(n, -1),
            mask_feats.reshape(n, -1),
            bag.astype(np.float32),
            hand_one_hot,
            left_feature,
        ],
        axis=1,
    )


class BatchGame:
    """``n`` rounds advanced in lockstep."""

    def __init__(
        self,
        n: int,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        sequences: np.ndarray | None = None,
    ):
        if n < 1:
            raise ValueError("batch size must be positive")
        self.n = int(n)
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.rows = np.arange(self.n)
        self.boards = np.full((self.n, N_CELLS), EMPTY, dtype=np.int64)
        self.bag = np.ones((self.n, N_TILES), dtype=bool)
        self.left = np.full(self.n, N_TILES_PER_ROUND, dtype=np.int64)
        #: Optional fixed draw sequence per game, shape ``(n, 19)``.
        self.sequences: np.ndarray | None = None
        self.step = 0
        if sequences is not None:
            sequences = np.asarray(sequences, dtype=np.int64)
            if sequences.shape != (self.n, N_TILES_PER_ROUND):
                raise ValueError(f"sequences must have shape ({self.n}, {N_TILES_PER_ROUND})")
            self.sequences = sequences
            self.hand = sequences[:, 0].copy()
            self.bag[self.rows, self.hand] = False
        else:
            self.hand = np.zeros(self.n, dtype=np.int64)
            self._draw()

    # ----------------------------------------------------------------- shake
    def _draw(self) -> None:
        if self.sequences is not None:
            self.step += 1
            if self.step >= N_TILES_PER_ROUND:
                return
            self.hand = self.sequences[:, self.step].copy()
            self.bag[self.rows, self.hand] = False
            return
        keys = np.where(self.bag, self.rng.random(self.bag.shape), np.inf)
        hand = keys.argmin(axis=1)
        self.hand = hand.astype(np.int64)
        self.bag[self.rows, self.hand] = False

    def place(self, cells: np.ndarray) -> None:
        """Place each game's hand tile on ``cells`` and draw the next tile."""
        cells = np.asarray(cells, dtype=np.int64)
        if cells.shape != (self.n,):
            raise ValueError(f"expected {self.n} cells, got {cells.shape}")
        active = self.left > 0
        occupied = self.boards[self.rows, cells] != EMPTY
        bad = active & occupied
        if bad.any():
            raise ValueError(f"illegal placement in game(s) {np.flatnonzero(bad).tolist()}")
        self.boards[self.rows[active], cells[active]] = self.hand[active]
        self.left = np.maximum(self.left - 1, 0)
        if (self.left > 0).all():
            self._draw()

    # --------------------------------------------------------------- queries
    @property
    def done(self) -> bool:
        return bool((self.left == 0).all())

    def mask(self) -> np.ndarray:
        """Boolean ``(n, 19)`` mask of legal cells."""
        legal = self.boards == EMPTY
        return legal & (self.left > 0)[:, None]

    def scores(self) -> np.ndarray:
        """Final scores of the current boards (meaningful once finished)."""
        return scores_batch(self.boards)

    def optimistic(self) -> np.ndarray:
        return optimistic_scores_batch(self.boards)

    def observation(self) -> np.ndarray:
        """Feature matrix ``(n, observation_size)`` matching the scalar env."""
        return observation_from_parts(self.boards, self.bag, self.hand, self.left)

    def clone(self) -> BatchGame:
        other = BatchGame.__new__(BatchGame)
        other.n = self.n
        other.rng = self.rng
        other.rows = self.rows
        other.boards = self.boards.copy()
        other.bag = self.bag.copy()
        other.hand = self.hand.copy()
        other.left = self.left.copy()
        return other
