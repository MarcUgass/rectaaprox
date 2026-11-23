"""Exact solver for k = 1: the single rectangle with the smallest error.

Tries every rectangle of the matrix and keeps the one with the largest gain
(weight of the 1s it covers minus weight of the 0s it covers), using the
summed-area table to score each candidate in constant time.

Cost: O(N^2 C^2) candidates for an N x C matrix (about 1.6 million for 50 x 50).
"""

from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable


def exact_k1(matrix, weights=None) -> list[Rectangle]:
    """Best single rectangle; an empty list if no rectangle beats placing nothing.

    Ties are broken by the scanning order (first rows, then columns), so the result
    is always the same for the same input.
    """
    sat = SummedAreaTable(matrix, weights)
    s = sat.table  # local name: faster inside the loops
    n_rows, n_cols = sat.shape
    best, best_gain = None, 0.0  # gain 0 = no rectangle at all
    for r1 in range(n_rows):
        for r2 in range(r1 + 1, n_rows + 1):
            top, bottom = s[r1], s[r2]
            for c1 in range(n_cols):
                left = bottom[c1] - top[c1]
                for c2 in range(c1 + 1, n_cols + 1):
                    gain = bottom[c2] - top[c2] - left  # = sat.gain_bounds(r1, r2, c1, c2)
                    if gain > best_gain:
                        best, best_gain = (r1, r2, c1, c2), gain
    return [] if best is None else [Rectangle(*best)]
