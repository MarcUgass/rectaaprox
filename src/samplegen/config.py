"""Tunable parameters of the sample generator (samples/synthetic/README.md, sections 3-5)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    """Size level: matrix sides in [min_size, max_size] and maximum shape complexity."""

    min_size: int
    max_size: int
    max_notches: int  # free shapes: free1 .. free{max_notches}
    max_kzero: int  # kzero shapes: kzero1 .. kzero{max_kzero}; stairs3 .. stairs{max_kzero}


LEVELS: dict[str, Level] = {
    "mini": Level(min_size=4, max_size=7, max_notches=2, max_kzero=4),
    "small": Level(min_size=8, max_size=15, max_notches=4, max_kzero=6),
    "medium": Level(min_size=16, max_size=31, max_notches=6, max_kzero=8),
    "large": Level(min_size=32, max_size=50, max_notches=10, max_kzero=12),
}

def level_for_size(side: int) -> str | None:
    """Level whose size range contains ``side`` (None if it is outside every level)."""
    for name, level in LEVELS.items():
        if level.min_size <= side <= level.max_size:
            return name
    return None


DEFAULT_COPIES = 3  # samples (different seeds) per combination
STAIRCASE_COPIES_FACTOR = 3  # cut / cutnotch shapes get this many times more copies
STAIRS_MIN = 3  # stairs with 2 steps is an L
WEIGHT_MODES = ("uniform",)  # "ratio" and "hanan" will come later

# Realism limits
MIN_THICKNESS = 2  # arms and notches: at least this many cells...
MIN_THICKNESS_FRACTION = 0.10  # ...and at least this share of the side
MIN_FILL = 0.50  # free, kzero and cut shapes: module cells / window cells

# cut shapes: each diagonal cut takes this share of each side it touches
CUT_FRACTION = (0.15, 0.85)
CUT_EDGE_FREE = 0.10  # share of every side that cuts must leave untouched
NOTCH_MAX_DEPTH = 0.50  # notches go at most this far into the shape
