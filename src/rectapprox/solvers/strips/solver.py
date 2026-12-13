"""``method="strips"``: the best strip of every row, then join neighbours down to k.

1. Strips: the best range of columns of every row (Kadane's method in 1D).
2. While there are more than k, take the move that loses the least gain: drop a strip, or
   join two neighbours into one rectangle that spans the rows of both, with the best range
   of columns for those rows (computed again, so it may be narrower or wider than both).
3. The same with columns instead of rows; the better of the two solutions is returned.

For an N x M matrix, step 1 costs N·M and there are fewer than N joins, each needing at
most two new ranges (M steps each): O(N·M), plus O(N^2) to look for the best move. It is a
heuristic: the rectangles are always stacked in one direction.
"""

import numpy as np

from rectapprox.compress import solve_compressed
from rectapprox.ranges import best_range, best_ranges
from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable

_EPS = 1e-9


def strips(matrix, k: int, weights=None, compress: bool = True) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles, stacked by rows or by columns.

    ``compress`` (default True): run on the matrix with identical consecutive rows and
    columns merged (``rectapprox.compress``): faster, and each strip is a whole group of
    equal rows.
    """
    if compress:
        return solve_compressed(strips, matrix, k, weights, compress=False)
    table = SummedAreaTable(matrix, weights).table
    if min(table.shape) < 2:  # no rows or no columns
        return []
    by_rows, by_cols = _stack(table, k), _stack(table.T, k)
    gain_rows, gain_cols = (sum(s[4] for s in stack) for stack in (by_rows, by_cols))
    if gain_cols > gain_rows + _EPS or (gain_cols >= gain_rows - _EPS
                                        and len(by_cols) < len(by_rows)):
        return [Rectangle(lo, hi, start, end) for start, end, lo, hi, _ in by_cols]
    return [Rectangle(start, end, lo, hi) for start, end, lo, hi, _ in by_rows]


def _stack(table: np.ndarray, k: int) -> list[tuple]:
    """At most k strips (start, end, lo, hi, gain): rows start:end, columns lo:hi."""
    def join(a, b):
        start, end = a[0], b[1]
        return (start, end, *best_range(table[end] - table[start]))

    lo, hi, gain = best_ranges(table[1:] - table[:-1])  # one band per row
    stack = [(i, i + 1, int(lo[i]), int(hi[i]), float(gain[i]))
             for i in range(len(gain)) if gain[i] > 0]
    joined = [join(a, b) for a, b in zip(stack, stack[1:])]  # joined[i]: strips i and i + 1
    while joined:
        change = [j[4] - a[4] - b[4] for j, a, b in zip(joined, stack, stack[1:])]
        i = max(range(len(joined)), key=change.__getitem__)
        weakest = min(range(len(stack)), key=lambda s: stack[s][4])
        if len(stack) <= k and change[i] < -_EPS:
            break  # few enough, and no join is free
        if change[i] >= -stack[weakest][4]:
            stack[i:i + 2] = [joined.pop(i)]
            outdated = (i - 1, i)
        else:
            del stack[weakest]
            joined.pop(min(weakest, len(joined) - 1))
            outdated = (weakest - 1,)
        for j in outdated:
            if 0 <= j < len(joined):
                joined[j] = join(stack[j], stack[j + 1])
    return stack
