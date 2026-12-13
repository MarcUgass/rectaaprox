"""Exact solvers for k = 1: the single rectangle with the smallest error.

The best rectangle is the one with the largest gain (weight of the 1s it covers minus
weight of the 0s it covers). Two ways to find it, both exact:

- ``exact_k1`` (brute force): tries every rectangle, scoring each one in constant time
  with the summed-area table. O(N^2 C^2) rectangles (about 1.6 million for 50 x 50).
  Kept as the reference: easy to check.
- ``kadane_k1`` (2D maximum subarray, Kadane's idea): for every band of rows, the best
  range of columns is found in one pass with a running minimum. O(N^2 C).

They always reach the same gain; on ties they may return different rectangles.
"""

import numpy as np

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


def kadane_k1(matrix, weights=None) -> list[Rectangle]:
    """Best single rectangle with the 2D maximum subarray method (same gain as ``exact_k1``).

    For a band of rows r1:r2, let ``P[c]`` be the gain of the columns 0:c of the band
    (prefix sums, ``P[0] = 0``). The gain of columns c1:c2 is ``P[c2] - P[c1]``, so the
    best rectangle of the band ending at column c2 starts where ``P`` is lowest before
    c2: ``P[c2] - min(P[0..c2-1])``. A running minimum gives it for every c2 in one pass
    (this is Kadane's algorithm written with prefix sums). All bands that start at the
    same row r1 are processed at once with numpy.

    The cost is N^2 C (pairs of rows x one pass over the columns), so a matrix with fewer
    columns than rows is solved transposed (C^2 N is smaller) and the rectangles are
    transposed back.

    Returns an empty list if no rectangle beats placing nothing. Ties: the first band
    (top row, then bottom row), then the leftmost end column, then the leftmost start
    (in the transposed matrix if it was transposed).
    """
    m = np.asarray(matrix)
    if m.ndim == 2 and m.shape[1] < m.shape[0]:  # fewer columns than rows: cheaper transposed
        w = None if weights is None else np.asarray(weights).T
        return [r.transposed() for r in kadane_k1(m.T, w)]
    sat = SummedAreaTable(m, weights)
    s = sat.table
    n_rows, n_cols = sat.shape
    best, best_gain = None, 0.0  # gain 0 = no rectangle at all
    for r1 in range(n_rows):
        prefix = s[r1 + 1:] - s[r1]  # row i: P of the band r1:(r1 + 1 + i)
        lowest = np.minimum.accumulate(prefix[:, :-1], axis=1)  # min(P[0..c2-1]) for c2 = 1..C
        gains = prefix[:, 1:] - lowest  # best rectangle of each band ending at each c2
        i = int(np.argmax(gains))
        row, col = divmod(i, n_cols)
        if gains[row, col] > best_gain:
            c2 = col + 1
            c1 = int(np.argmin(prefix[row, :c2]))
            best, best_gain = (r1, r1 + 1 + row, c1, c2), gains[row, col]
    return [] if best is None else [Rectangle(*best)]
