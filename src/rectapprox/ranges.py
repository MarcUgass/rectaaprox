"""Best range of a band (Kadane's method in 1D), shared by several solvers.

A *band* is a group of consecutive rows (or columns) seen as one line. It is given by its
running sums, e.g. ``table[r2] - table[r1]`` for rows r1:r2 of a summed-area table, so the
gain of the range lo:hi is ``band[hi] - band[lo]``.
"""

import numpy as np


def best_range(band: np.ndarray) -> tuple[int, int, float]:
    """(lo, hi, gain) of the best non-empty range of one band, in one pass."""
    lowest = np.minimum.accumulate(band[:-1])  # smallest running sum to the left of each hi
    gains = band[1:] - lowest
    i = int(gains.argmax())
    return int(band[:i + 1].argmin()), i + 1, float(gains[i])


def best_ranges(bands: np.ndarray) -> tuple:
    """Best range of every band (one per row of ``bands``), all at once.

    For each lo, the best hi is where the sum is largest to the right of lo (``right_max``,
    one pass from the right), so a band of length L costs L steps instead of trying the
    L^2 / 2 pairs. Ties are broken as trying every pair in order would do: smallest lo,
    then smallest hi. Returns (lo, hi, gain) arrays.
    """
    n, width = bands.shape
    right_max = np.maximum.accumulate(bands[:, :0:-1], axis=1)[:, ::-1]  # max of bands[lo+1:]
    by_lo = right_max - bands[:, :-1]  # best gain of a range starting at lo
    gain = by_lo.max(axis=1)
    lo = (by_lo == gain[:, None]).argmax(axis=1)
    target = right_max[np.arange(n), lo]
    after_lo = np.arange(width)[None, :] > lo[:, None]
    hi = ((bands == target[:, None]) & after_lo).argmax(axis=1)
    return lo, hi, gain
