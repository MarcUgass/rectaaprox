"""``method="chords"``: cut the shape along chords, then merge or drop pieces down to k.

The partition (``chord_partition``) covers the 1s exactly with ``k_zero`` rectangles, so for
k >= k_zero the error is 0. For k < k_zero there are too many pieces: while there are more
than k, take the move that loses the least gain: drop one piece, or replace two pieces by
the smallest rectangle that holds both (it may cover 0s) if it does not overlap any other
piece (``merge="greedy"``). (Keeping the k pieces with the most gain, as they are, was
tried and lost by far: it can only leave cells out, never cover a few 0s to keep many 1s.)

``merge="chain"``: the pieces are split into bands by the horizontal lines that cross no
piece (a staircase: one band per step). A dynamic programme picks at most k groups of
consecutive bands, each turned into the smallest rectangle holding its pieces (bands left
out are not covered), with the most gain: exact over those choices, B^2 * k steps for B
bands. The same with vertical lines, and the greedy merge as a fallback: the best of the
three is returned, so it is never worse than ``"greedy"``.
"""

from rectapprox.compress import solve_compressed
from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable
from rectapprox.solvers.chords.partition import chord_partition

MERGES = ("greedy", "chain")
_EPS = 1e-9


def chords(matrix, k: int, weights=None, merge: str = "greedy",
           compress: bool = True) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles from the chord partition of the shape.

    ``merge``: how to go down from ``k_zero`` pieces to ``k``: ``"greedy"`` (default, one
    drop / merge at a time) or ``"chain"`` (groups of consecutive bands, see the module).
    ``compress`` (default True): cut the matrix with identical consecutive rows and columns
    merged (same number of pieces, much faster).
    """
    if merge not in MERGES:
        raise ValueError(f"merge must be one of {MERGES}, not {merge!r}")
    if compress:
        return solve_compressed(chords, matrix, k, weights, merge=merge, compress=False)
    sat = SummedAreaTable(matrix, weights)
    pieces = chord_partition(matrix)
    if merge == "greedy":
        best = _merge_or_drop(pieces, k, sat)
    else:
        best = _best_of([_merge_or_drop(pieces, k, sat), _chain(pieces, k, sat, by_rows=True),
                         _chain(pieces, k, sat, by_rows=False)], sat)
    return [Rectangle(*r) for r in best]


def _best_of(solutions: list, sat: SummedAreaTable) -> list:
    """The solution with the most gain; on ties, the one with fewer rectangles (then the first)."""
    def gain(sol):
        return sum(sat.gain_bounds(*r) for r in sol)
    best = solutions[0]
    for sol in solutions[1:]:
        if gain(sol) > gain(best) + _EPS or (abs(gain(sol) - gain(best)) <= _EPS
                                              and len(sol) < len(best)):
            best = sol
    return best


def _bands(pieces: list, by_rows: bool) -> list:
    """Split the pieces into bands by the lines (horizontal if ``by_rows``) crossing none."""
    lo, hi = (0, 1) if by_rows else (2, 3)
    pieces = sorted(pieces, key=lambda r: (r[lo], r[hi]))
    bands, end = [], None
    for r in pieces:
        if end is None or r[lo] >= end:  # a line at r[lo] crosses no earlier piece
            bands.append([])
        bands[-1].append(r)
        end = r[hi] if end is None else max(end, r[hi])
    return bands


def _chain(pieces: list, k: int, sat: SummedAreaTable, by_rows: bool) -> list:
    """Best choice of at most k groups of consecutive bands, each covered by its bounding box."""
    bands = _bands(pieces, by_rows)
    n = len(bands)
    # box[s][e]: bounding box of the pieces in bands s..e; gain[s][e]: its gain
    box = [[None] * n for _ in range(n)]
    gain = [[0.0] * n for _ in range(n)]
    for s in range(n):
        b = None
        for e in range(s, n):
            for r in bands[e]:
                b = r if b is None else (min(b[0], r[0]), max(b[1], r[1]),
                                         min(b[2], r[2]), max(b[3], r[3]))
            box[s][e] = b
            gain[s][e] = sat.gain_bounds(*b)
    # best[i][j] = (gain, number of rectangles, previous state) using the first i bands
    # and at most j groups; prev = (s, j - 1) if bands s..i-1 form a group, else (i - 1, j)
    best = [[(0.0, 0, None)] * (k + 1)] + [[None] * (k + 1) for _ in range(n)]
    for i in range(1, n + 1):
        for j in range(k + 1):
            g, c, _ = best[i - 1][j]
            cand = (g, c, (i - 1, j, None))  # band i-1 left out
            if j > 0:
                for s in range(i):
                    g2, c2, _ = best[s][j - 1]
                    g2 += gain[s][i - 1]
                    c2 += 1
                    if g2 > cand[0] + _EPS or (abs(g2 - cand[0]) <= _EPS and c2 < cand[1]):
                        cand = (g2, c2, (s, j - 1, (s, i - 1)))
            best[i][j] = cand
    out, i, j = [], n, k
    while i > 0:
        pi, pj, group = best[i][j][2]
        if group is not None:
            out.append(box[group[0]][group[1]])
        i, j = pi, pj
    return out[::-1]


def _overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def _merge_or_drop(pieces: list, k: int, sat: SummedAreaTable) -> list:
    pieces = list(pieces)
    gains = [sat.gain_bounds(*r) for r in pieces]
    while len(pieces) > k:
        # dropping the weakest piece is always possible
        best_i = min(range(len(pieces)), key=lambda i: gains[i])
        best = (-gains[best_i], "drop", best_i, None, None)
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                a, b = pieces[i], pieces[j]
                box = (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
                if any(_overlaps(box, pieces[o]) for o in range(len(pieces)) if o not in (i, j)):
                    continue
                g = sat.gain_bounds(*box)
                change = g - gains[i] - gains[j]
                if change > best[0] + 1e-9:
                    best = (change, "merge", i, j, (box, g))
        _, move, i, j, extra = best
        if move == "drop":
            del pieces[i], gains[i]
        else:
            box, g = extra
            for idx in (j, i):  # j > i: delete the later one first
                del pieces[idx], gains[idx]
            pieces.append(box)
            gains.append(g)
    return pieces
