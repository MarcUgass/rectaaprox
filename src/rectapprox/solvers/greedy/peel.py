"""Greedy "peeling": take the best rectangle, forbid its cells, repeat.

1. Find the best single rectangle of the matrix (as in k = 1).
2. Forbid its cells: any later rectangle that touches them gets a hugely negative gain,
   so the rectangles never overlap.
3. Repeat until there are k rectangles or no rectangle has a positive gain left.

Simple and fast, but it commits to the first rectangle: the best rectangle on its own is
not always part of the best set (it may block a better pair).
"""

import numpy as np

from rectapprox.compress import solve_compressed
from rectapprox.error import prepare_weights
from rectapprox.rectangle import Rectangle


def _best_rectangle(gain: np.ndarray):
    """Best rectangle of a gain matrix (every rectangle, one band of rows at a time)."""
    n_rows, n_cols = gain.shape
    table = np.zeros((n_rows + 1, n_cols + 1))
    table[1:, 1:] = gain.cumsum(axis=0).cumsum(axis=1)
    c1_grid, c2_grid = np.triu_indices(n_cols + 1, k=1)
    best, best_rect = 0.0, None
    for r1 in range(n_rows):
        for r2 in range(r1 + 1, n_rows + 1):
            band = table[r2] - table[r1]
            g = band[c2_grid] - band[c1_grid]
            i = int(np.argmax(g))
            if g[i] > best:
                best, best_rect = g[i], Rectangle(r1, r2, int(c1_grid[i]), int(c2_grid[i]))
    return best_rect


def greedy_peel(matrix, k: int, weights=None, compress: bool = True) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles chosen one after another (best first).

    ``compress`` (default True): run on the matrix with identical consecutive rows and
    columns merged (``rectapprox.compress``). Same result, faster: each step is an exact
    best-rectangle search, and forbidding a rectangle made of whole groups keeps the rows
    of each group identical.
    """
    if compress:
        return solve_compressed(greedy_peel, matrix, k, weights, compress=False)
    m = np.asarray(matrix, dtype=bool)
    a = prepare_weights(m, weights)
    gain = np.where(m, a, -a)
    forbidden = -(np.abs(gain).sum() + 1)  # one forbidden cell outweighs any rectangle
    rects = []
    for _ in range(k):
        r = _best_rectangle(gain)
        if r is None:  # nothing with a positive gain is left
            break
        rects.append(r)
        gain[r.slices] = forbidden
    return rects
