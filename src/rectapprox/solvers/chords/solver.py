"""``method="chords"``: cut the shape along chords, then merge or drop pieces down to k.

The partition (``chord_partition``) covers the 1s exactly with ``k_zero`` rectangles, so for
k >= k_zero the error is 0. For k < k_zero there are too many pieces: while there are more
than k, take the move that loses the least gain: drop one piece, or replace two pieces by
the smallest rectangle that holds both (it may cover 0s) if it does not overlap any other
piece. (Keeping the k pieces with the most gain, as they are, was tried and lost by far:
it can only leave cells out, never cover a few 0s to keep many 1s.)
"""

from rectapprox.compress import solve_compressed
from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable
from rectapprox.solvers.chords.partition import chord_partition

def chords(matrix, k: int, weights=None, compress: bool = True) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles from the chord partition of the shape.

    ``compress`` (default True): cut the matrix with identical consecutive rows and columns
    merged (same number of pieces, much faster).
    """
    if compress:
        return solve_compressed(chords, matrix, k, weights, compress=False)
    sat = SummedAreaTable(matrix, weights)
    pieces = chord_partition(matrix)
    return [Rectangle(*r) for r in _merge_or_drop(pieces, k, sat)]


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
