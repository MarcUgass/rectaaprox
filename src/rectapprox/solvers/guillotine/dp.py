"""Table over every region: the best solution that straight cuts can separate, any k.

A set of disjoint rectangles is *guillotine* if a straight cut (a whole row or column line
of the region) leaves some of them on one side and the rest on the other, without crossing
any, and each side can be split again the same way. For k <= 3 every set of disjoint
rectangles is guillotine (this is what ``exact_k2`` and ``exact_k3`` use), so the table is
exact there (``method="guillotine"`` still uses those faster solvers for k <= 3). From k = 4 on, a "pinwheel" (four rectangles around a centre, none of them
separable by a straight cut) is not guillotine: the method gives the best guillotine
solution, which may be worse than the optimum.

Tables over every region ``[r1:r2, c1:c2]`` of the matrix:

- ``best[1][region]``: best single rectangle inside the region (or nothing);
- ``best[j][region]`` = max(``best[j-1][region]``,
  over every cut of the region and every split a + b = j:
  ``best[a][one side] + best[b][other side]``).

Values are ``(k + 1) * gain - rectangles`` when the gains are integers (weights 1, or a
compressed matrix), so that on ties the solution with fewer rectangles wins, as in the
other methods. Cost: about k² · N²·C² · (N + C) / 6 operations and (k + 2) tables of
(N + 1)²·(C + 1)² numbers, fine for compressed matrices up to ~45 × 45.
"""

import numpy as np

from rectapprox.compress import solve_compressed
from rectapprox.error import prepare_weights
from rectapprox.rectangle import Rectangle


def guillotine_table(matrix, k: int, weights=None, compress: bool = True) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles: the best solution that straight cuts can separate.

    Exact for k <= 3; for k >= 4 it can miss "pinwheel" solutions.
    ``compress`` (default True): solve the matrix with identical consecutive rows and
    columns merged (same result, much smaller tables).
    """
    if compress:
        return solve_compressed(guillotine_table, matrix, k, weights, compress=False)
    m = np.asarray(matrix, dtype=bool)
    a = prepare_weights(m, weights)
    tables = _tables(np.where(m, a, -a), k, integral=bool(np.allclose(a, np.round(a))))
    n_rows, n_cols = m.shape
    return [Rectangle(*r) for r in _recover(tables, k, 0, n_rows, 0, n_cols)]


def _tables(gain: np.ndarray, k: int, integral: bool) -> dict:
    n_rows, n_cols = gain.shape
    sat = np.zeros((n_rows + 1, n_cols + 1))
    sat[1:, 1:] = gain.cumsum(axis=0).cumsum(axis=1)
    # gain of every region, indexed [r1, r2, c1, c2]
    region = (sat[None, :, None, :] - sat[:, None, None, :]
              - sat[None, :, :, None] + sat[:, None, :, None])
    r1, r2 = np.arange(n_rows + 1)[:, None], np.arange(n_rows + 1)[None, :]
    c1, c2 = np.arange(n_cols + 1)[:, None], np.arange(n_cols + 1)[None, :]
    valid = (r1 < r2)[:, :, None, None] & (c1 < c2)[None, None, :, :]
    scale, penalty = (k + 1, 1.0) if integral else (1, 0.0)

    # the region itself as one rectangle, if it adds gain (else nothing: value 0)
    own = np.where(region > 1e-9, scale * region - penalty, 0.0)
    own[~valid] = -np.inf
    # best[1]: best rectangle contained in the region = max over shorter row bands, then
    # over shorter column bands (each by increasing length)
    best1 = own.copy()
    for length in range(2, n_rows + 1):
        for top in range(n_rows - length + 1):
            bottom = top + length
            np.maximum(best1[top, bottom], best1[top + 1, bottom], out=best1[top, bottom])
            np.maximum(best1[top, bottom], best1[top, bottom - 1], out=best1[top, bottom])
    for length in range(2, n_cols + 1):
        for left in range(n_cols - length + 1):
            right = left + length
            np.maximum(best1[:, :, left, right], best1[:, :, left + 1, right], out=best1[:, :, left, right])
            np.maximum(best1[:, :, left, right], best1[:, :, left, right - 1], out=best1[:, :, left, right])

    best = {1: best1}
    for j in range(2, k + 1):
        bj = best[j - 1].copy()
        for a in range(1, j):
            first, second = best[a], best[j - a]
            for s in range(1, n_rows):  # horizontal cut at row line s: top gets a
                np.maximum(bj[:s, s + 1:], first[:s, s][:, None] + second[s, s + 1:][None, :],
                           out=bj[:s, s + 1:])
            for s in range(1, n_cols):  # vertical cut at column line s: left gets a
                np.maximum(bj[:, :, :s, s + 1:],
                           first[:, :, :s, s][:, :, :, None] + second[:, :, s, s + 1:][:, :, None, :],
                           out=bj[:, :, :s, s + 1:])
        best[j] = bj
    return {"own": own, "best": best}


def _recover(tables: dict, j: int, r1: int, r2: int, c1: int, c2: int) -> list[tuple]:
    """The rectangles behind ``best[j][r1, r2, c1, c2]`` (follow the choices back)."""
    best, own = tables["best"], tables["own"]
    value = best[j][r1, r2, c1, c2]
    while j > 1 and best[j - 1][r1, r2, c1, c2] >= value:   # fewer rectangles do as well
        j -= 1
    if j == 1:
        return _recover_one(best[1], own, r1, r2, c1, c2)
    for a in range(1, j):
        for s in range(r1 + 1, r2):
            if best[a][r1, s, c1, c2] + best[j - a][s, r2, c1, c2] >= value:
                return _recover(tables, a, r1, s, c1, c2) + _recover(tables, j - a, s, r2, c1, c2)
        for s in range(c1 + 1, c2):
            if best[a][r1, r2, c1, s] + best[j - a][r1, r2, s, c2] >= value:
                return _recover(tables, a, r1, r2, c1, s) + _recover(tables, j - a, r1, r2, s, c2)
    raise AssertionError("guillotine tables are inconsistent")


def _recover_one(best1, own, r1, r2, c1, c2) -> list[tuple]:
    value = best1[r1, r2, c1, c2]
    if value <= 0:
        return []
    while own[r1, r2, c1, c2] < value:  # shrink towards the region that holds the best one
        if r2 - r1 > 1 and best1[r1 + 1, r2, c1, c2] >= value:
            r1 += 1
        elif r2 - r1 > 1 and best1[r1, r2 - 1, c1, c2] >= value:
            r2 -= 1
        elif c2 - c1 > 1 and best1[r1, r2, c1 + 1, c2] >= value:
            c1 += 1
        else:
            c2 -= 1
    return [(r1, r2, c1, c2)]
