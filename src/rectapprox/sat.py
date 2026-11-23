"""Summed-area table (SAT) of the gain, to score any rectangle in constant time.

Each cell has a *gain*: ``+weight`` if it belongs to the module (1) and ``-weight``
otherwise (0). The gain of a rectangle is "weight of the 1s it covers minus weight
of the 0s it covers", i.e. how much it reduces the error compared with not placing
it. For a set of disjoint rectangles::

    error = module_weight - sum of their gains

The table ``S`` stores, for every corner (i, j), the total gain of ``M[0:i, 0:j]``.
The gain of any rectangle then takes 4 look-ups, whatever its size::

    gain(M[r1:r2, c1:c2]) = S[r2, c2] - S[r1, c2] - S[r2, c1] + S[r1, c1]

Algorithms use this table to try many candidate rectangles quickly; ``evaluate``
remains the reference to check a finished solution.
"""

import numpy as np

from rectapprox.error import prepare_weights
from rectapprox.rectangle import Rectangle


class SummedAreaTable:
    """Gain of any rectangle of ``matrix`` in constant time."""

    def __init__(self, matrix, weights=None):
        m = np.asarray(matrix, dtype=bool)
        if m.ndim != 2:
            raise ValueError(f"Expected a 2D matrix, got shape {m.shape}")
        a = prepare_weights(m, weights)
        gain = np.where(m, a, -a)
        self.shape: tuple[int, int] = m.shape
        self.module_weight = float(a[m].sum())
        self.table = np.zeros((m.shape[0] + 1, m.shape[1] + 1))
        self.table[1:, 1:] = gain.cumsum(axis=0).cumsum(axis=1)

    def gain_bounds(self, r1: int, r2: int, c1: int, c2: int) -> float:
        """Gain of ``M[r1:r2, c1:c2]``. No checks: meant for algorithms' inner loops."""
        s = self.table
        return s[r2, c2] - s[r1, c2] - s[r2, c1] + s[r1, c1]

    def gain(self, rect: Rectangle) -> float:
        """Gain of a rectangle (weight of 1s covered minus weight of 0s covered)."""
        n_rows, n_cols = self.shape
        if rect.r2 > n_rows or rect.c2 > n_cols:
            raise ValueError(f"{rect} does not fit in a {n_rows}x{n_cols} matrix")
        return self.gain_bounds(rect.r1, rect.r2, rect.c1, rect.c2)

    def error(self, rects: list[Rectangle]) -> float:
        """Total error of a set of rectangles, assumed disjoint (not checked here)."""
        return self.module_weight - sum(self.gain(r) for r in rects)
