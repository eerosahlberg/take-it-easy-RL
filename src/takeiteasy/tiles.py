"""The 27 tiles of *Take It Easy*.

Every tile is a triple-cross of three coloured, numbered stripes.  Rules
require the numbers to stay upright, so each stripe family is always printed on
the same axis:

===================  ==========================  ==============================
axis                 stripe values               board direction
===================  ==========================  ==============================
vertical             ``{1, 5, 9}``               :data:`board.DIRECTION_VERTICAL`
lower-left -> upper-right  ``{2, 6, 7}``          :data:`board.DIRECTION_LOWER_LEFT`
upper-left -> lower-right  ``{3, 4, 8}``          :data:`board.DIRECTION_UPPER_LEFT`
===================  ==========================  ==============================

Three independent choices of three values give exactly ``3 * 3 * 3 = 27``
tiles, matching the physical set.  A tile is stored as the ordered triple
``(vertical, lower_left, upper_left)`` and encoded as
``index = a * 9 + b * 3 + c`` with ``a = (vertical - 1) // 4`` etc.

The physical tiles additionally carry a sun or moon symbol which is purely
decorative in the standard game (it is only used by the optional
adjacency/scoring variants).  The sun/moon assignment cannot be derived from
the rules, so :data:`SUN_MOON` is intentionally ``None`` rather than guessed.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "VALUE_SETS",
    "N_TILES",
    "N_VALUE_SETS",
    "TILE_VALUES",
    "N_TILES_PER_ROUND",
    "TILE_ARRAY",
    "SUN_MOON",
    "tile_index",
    "tile_values",
    "tiles_with_value",
]

#: Stripe values per axis, in :mod:`takeiteasy.board` direction order.
VALUE_SETS: tuple[tuple[int, ...], ...] = ((1, 5, 9), (2, 6, 7), (3, 4, 8))
N_VALUE_SETS = 3
N_TILES = 27

#: Number of tiles each player draws and places in one round.
N_TILES_PER_ROUND = 19

#: ``TILE_VALUES[i]`` -> ``(vertical, lower_left, upper_left)`` stripe values.
TILE_VALUES: tuple[tuple[int, int, int], ...] = tuple(
    tuple(VALUE_SETS[d][(i // (3 ** (2 - d))) % 3] for d in range(3)) for i in range(N_TILES)
)

#: ``TILE_ARRAY[i, d]`` -> value of tile ``i`` along direction ``d``.
TILE_ARRAY = np.array(TILE_VALUES, dtype=np.int64)

#: Sun/moon markings are unknown from the published rules; left unset on purpose.
SUN_MOON: tuple[bool, ...] | None = None


def tile_index(vertical: int, lower_left: int, upper_left: int) -> int:
    """Index of the tile whose stripes read ``vertical-lower_left-upper_left``."""
    a = VALUE_SETS[0].index(vertical)
    b = VALUE_SETS[1].index(lower_left)
    c = VALUE_SETS[2].index(upper_left)
    return a * 9 + b * 3 + c


def tile_values(index: int) -> tuple[int, int, int]:
    """Stripe values ``(vertical, lower_left, upper_left)`` of tile ``index``."""
    return TILE_VALUES[index]


def tiles_with_value(direction: int, value: int) -> frozenset[int]:
    """Indices of tiles carrying ``value`` on ``direction``."""
    return frozenset(int(i) for i in np.flatnonzero(TILE_ARRAY[:, direction] == value))
