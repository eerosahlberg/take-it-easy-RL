"""Take It Easy (Peter Burley, 1983): engine, Gymnasium environment and RL agents."""

from .board import (
    CELLS,
    EMPTY,
    LINE_LENGTHS,
    LINES,
    N_CELLS,
    N_DIRECTIONS,
    N_LINES,
)
from .game import GameState, random_draw_sequence
from .scoring import feasible_masks, score_board, score_lines
from .tiles import N_TILES, N_TILES_PER_ROUND, TILE_VALUES, VALUE_SETS, tile_index

__version__ = "0.1.0"

__all__ = [
    "CELLS",
    "EMPTY",
    "LINES",
    "LINE_LENGTHS",
    "N_CELLS",
    "N_DIRECTIONS",
    "N_LINES",
    "N_TILES",
    "N_TILES_PER_ROUND",
    "TILE_VALUES",
    "VALUE_SETS",
    "GameState",
    "feasible_masks",
    "random_draw_sequence",
    "score_board",
    "score_lines",
    "tile_index",
    "__version__",
]
