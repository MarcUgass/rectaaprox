"""Exact solver for k = 3 (two levels of guillotine cuts).

Three disjoint rectangles can always be split by a straight horizontal or vertical line
into two non-empty groups without cutting any of them: each pair of disjoint rectangles
is apart either in columns or in rows; if one rectangle is apart from both others in the
same direction, a line along one of its edges splits the set; and it is impossible for
every rectangle to have one "columns" partner and one "rows" partner (that would colour
the three sides of a triangle with two colours, each corner touching both). So the best
three rectangles are always: a first cut, one rectangle on one side, and on the other
side a pair split by a second cut. (With four rectangles this fails: a "pinwheel" around
a hole cannot be cut.)

After a first cut, the side with the pair is a half-plane (e.g. rows above line L), and
the second cut splits it into a half-plane and a strip (horizontal second cut) or into
two corners (vertical second cut). So, as in k = 2, everything comes from tables of
"best rectangle inside a region", filled in one pass over the bands of rows (Kadane's
trick) and completed with running maxima:

- corners: ``TL[L, v]`` = best rectangle with r2 <= L and c2 <= v (and TR, BL, BR);
- strips: ``RS[h, L]`` = best rectangle with rows inside h..L (and ``CS`` for columns);
- half-planes: corners that reach the border (above L = ``TL[L, C]``...).

Every candidate is one addition of table entries. Cost: N^2 C + N C^2 for an N x C matrix,
the same order as k = 2. A piece with gain <= 0 is left out (fewer rectangles), and ties
are resolved in favour of fewer rectangles.
"""

import numpy as np

from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable
from rectapprox.solvers.guillotine.k2 import _ends, _starts


class _Table:
    """Best gain (and its rectangle) for each cell of an array of regions."""

    def __init__(self, shape: tuple):
        self.gain = np.full(shape, -np.inf)
        self.rect = np.zeros(shape + (4,), dtype=int)  # r1, r2, c1, c2

    def offer(self, index, gains, rects) -> None:
        """Keep, cell by cell, the candidates that beat the current best (unique cells)."""
        current = self.gain[index]
        better = gains > current
        self.gain[index] = np.where(better, gains, current)
        self.rect[index] = np.where(better[..., None], rects, self.rect[index])

    def copy(self) -> "_Table":
        out = _Table(self.gain.shape)
        out.gain[...] = self.gain
        out.rect[...] = self.rect
        return out

    def running(self, axis: int, reverse: bool) -> "_Table":
        """New table: each cell = best of the cells before it along ``axis`` (after it if reverse)."""
        out = self.copy()
        gain, rect = np.moveaxis(out.gain, axis, 0), np.moveaxis(out.rect, axis, 0)  # views
        n = gain.shape[0]
        order = range(n - 2, -1, -1) if reverse else range(1, n)
        step = 1 if reverse else -1
        for i in order:
            prev = i + step
            better = gain[prev] > gain[i]
            gain[i] = np.where(better, gain[prev], gain[i])
            rect[i] = np.where(better[..., None], rect[prev], rect[i])
        return out


def _band_pass(s: np.ndarray, corners: bool = True) -> dict:
    """One pass over the bands of rows of the summed-area table ``s``.

    Always: ``band_best[r1, r2]`` = best rectangle whose rows are exactly r1..r2.
    With ``corners``: best rectangle with a given pair of edges on given lines:
    ``E[r2, c2]`` (bottom, right), ``F[r2, c1]`` (bottom, left), ``G[r1, c2]`` (top, right),
    ``H[r1, c1]`` (top, left).
    """
    n_rows, n_cols = s.shape[0] - 1, s.shape[1] - 1
    lines = (n_rows + 1, n_cols + 1)
    tables = {"band_best": _Table((n_rows + 1, n_rows + 1))}
    if corners:
        tables.update({name: _Table(lines) for name in "EFGH"})
    cols = np.arange(n_cols + 1)
    for r1 in range(n_rows):
        prefix = s[r1 + 1:] - s[r1]  # all the bands r1:r2 at once (r2 = r1 + 1 + band)
        n_bands = len(prefix)
        bands = np.arange(n_bands)
        r2s = r1 + 1 + bands
        end_gain, end_c1 = _ends(prefix)
        start_gain, start_c2 = _starts(prefix)

        c1 = start_gain.argmax(axis=1)  # best rectangle of each band
        rects = np.column_stack([np.full(n_bands, r1), r2s, c1, start_c2[bands, c1]])
        tables["band_best"].offer((np.full(n_bands, r1), r2s), start_gain[bands, c1], rects)
        if not corners:
            continue
        shape = (n_bands, n_cols + 1)
        row1 = np.full(shape, r1)
        row2 = np.broadcast_to(r2s[:, None], shape)
        col = np.broadcast_to(cols, shape)
        end_rects = np.stack([row1, row2, end_c1, col], axis=-1)
        start_rects = np.stack([row1, row2, col, start_c2], axis=-1)
        tables["E"].offer(r2s, end_gain, end_rects)  # each band has its own bottom line
        tables["F"].offer(r2s, start_gain, start_rects)
        b = end_gain.argmax(axis=0)  # all the bands share the top line r1: best per column line
        tables["G"].offer(r1, end_gain[b, cols], end_rects[b, cols])
        b = start_gain.argmax(axis=0)
        tables["H"].offer(r1, start_gain[b, cols], start_rects[b, cols])
    return tables


def _strips(band_best: _Table) -> _Table:
    """``strip[h, L]`` = best rectangle with rows (or columns) inside h..L (h < L)."""
    strip = band_best.copy()
    n = strip.gain.shape[0] - 1
    for length in range(2, n + 1):  # a strip = its own band or a strip one line shorter
        h = np.arange(0, n - length + 1)
        last = h + length
        for a, b in ((h + 1, last), (h, last - 1)):
            better = strip.gain[a, b] > strip.gain[h, last]
            strip.gain[h, last] = np.where(better, strip.gain[a, b], strip.gain[h, last])
            strip.rect[h, last] = np.where(better[:, None], strip.rect[a, b], strip.rect[h, last])
    return strip


def _best_option(*options):
    """Best of several families of options; returns (gain, n_rects, rects).

    Each option is ``(g1, rect1, g2, rect2)``: arrays (same length) of two pieces whose
    gains add up; ``g2 = None`` for a single piece. A piece with gain <= 0 is left out.
    Ties: fewer rectangles, then the first option.
    """
    best = (0.0, 0, [])
    for g1, q1, g2, q2 in options:
        if len(g1) == 0:
            continue
        p1 = np.maximum(g1, 0)
        p2 = np.zeros_like(p1) if g2 is None else np.maximum(g2, 0)
        totals = p1 + p2
        counts = (g1 > 0).astype(int) + (0 if g2 is None else (g2 > 0).astype(int))
        top = totals.max()
        tied = np.flatnonzero(totals >= top - 1e-9)
        i = int(tied[np.argmin(counts[tied])])
        if top > best[0] + 1e-9 or (abs(top - best[0]) <= 1e-9 and counts[i] < best[1]):
            rects = [q1[i]] if g1[i] > 0 else []
            if g2 is not None and g2[i] > 0:
                rects.append(q2[i])
            best = (float(totals[i]), int(counts[i]), rects)
    return best


def exact_k3(matrix, weights=None) -> list[Rectangle]:
    """Best set of at most 3 disjoint rectangles (fewest rectangles on ties)."""
    sat = SummedAreaTable(matrix, weights)
    s = sat.table
    n_rows, n_cols = sat.shape
    N, C = n_rows, n_cols

    # 1. one pass over the bands of rows (and one over the bands of columns, transposed)
    rows = _band_pass(s)
    col_band_best = _band_pass(np.ascontiguousarray(s.T), corners=False)["band_best"]
    col_band_best.rect = col_band_best.rect[..., [2, 3, 0, 1]]  # back to (r1, r2, c1, c2)

    # 2. running maxima: corners, strips and half-planes
    TL = rows["E"].running(0, False).running(1, False)  # r2 <= L, c2 <= v
    TR = rows["F"].running(0, False).running(1, True)   # r2 <= L, c1 >= v
    BL = rows["G"].running(0, True).running(1, False)   # r1 >= L, c2 <= v
    BR = rows["H"].running(0, True).running(1, True)    # r1 >= L, c1 >= v
    RS = _strips(rows["band_best"])  # rows inside h..L
    CS = _strips(col_band_best)      # columns inside u..v
    above = (TL.gain[:, C], TL.rect[:, C])  # r2 <= L
    below = (BR.gain[:, 0], BR.rect[:, 0])  # r1 >= L
    left = (TL.gain[N, :], TL.rect[N, :])   # c2 <= v
    right = (BR.gain[0, :], BR.rect[0, :])  # c1 >= v

    def one(half, line):
        g, r = half
        return (g[line:line + 1], r[line:line + 1], None, None)

    # 3. best pair in each half-plane (a second cut, horizontal or vertical)
    def pair_above(L):
        h, u = np.arange(1, L), np.arange(1, C)
        return _best_option(one(above, L),
                            (above[0][h], above[1][h], RS.gain[h, L], RS.rect[h, L]),
                            (TL.gain[L, u], TL.rect[L, u], TR.gain[L, u], TR.rect[L, u]))

    def pair_below(L):
        h, u = np.arange(L + 1, N), np.arange(1, C)
        return _best_option(one(below, L),
                            (RS.gain[L, h], RS.rect[L, h], below[0][h], below[1][h]),
                            (BL.gain[L, u], BL.rect[L, u], BR.gain[L, u], BR.rect[L, u]))

    def pair_left(v):
        u, h = np.arange(1, v), np.arange(1, N)
        return _best_option(one(left, v),
                            (left[0][u], left[1][u], CS.gain[u, v], CS.rect[u, v]),
                            (TL.gain[h, v], TL.rect[h, v], BL.gain[h, v], BL.rect[h, v]))

    def pair_right(v):
        u, h = np.arange(v + 1, C), np.arange(1, N)
        return _best_option(one(right, v),
                            (CS.gain[v, u], CS.rect[v, u], right[0][u], right[1][u]),
                            (TR.gain[h, v], TR.rect[h, v], BR.gain[h, v], BR.rect[h, v]))

    # 4. first cut: one rectangle on one side + the best pair on the other
    candidates = [_best_option(one(above, N))]  # the best single rectangle (or nothing)

    def add(single, pair):
        g, r = single
        gain, count, rects = pair
        if g > 0:
            gain, count, rects = gain + g, count + 1, [r] + rects
        candidates.append((gain, count, rects))

    for L in range(1, N):
        add((above[0][L], above[1][L]), pair_below(L))
        add((below[0][L], below[1][L]), pair_above(L))
    for v in range(1, C):
        add((left[0][v], left[1][v]), pair_right(v))
        add((right[0][v], right[1][v]), pair_left(v))

    best = candidates[0]
    for cand in candidates[1:]:
        if cand[0] > best[0] + 1e-9 or (abs(cand[0] - best[0]) <= 1e-9 and cand[1] < best[1]):
            best = cand
    return [Rectangle(*(int(v) for v in r)) for r in best[2]]
