"""Exact ``k_zero``: minimum number of disjoint rectangles that tile a shape exactly.

Classic result for rectilinear polygons without holes::

    k_zero = r - g + 1

- ``r``: number of reflex (concave) corners of the outline.
- good chord: horizontal or vertical segment, inside the shape, joining two reflex
  corners.
- ``g``: maximum number of good chords that do not cross (not even at an end point).
  Horizontal and vertical chords form a bipartite graph (an edge = they cross), so
  ``g = |H| + |V| - maximum matching``.

Equivalent to ``n/2 - g - 1`` with ``n`` the number of corners (see also
samples/README.md, "What is `k_zero`?").
"""

import numpy as np

from rectapprox.shape import has_holes, is_connected


def _walk(padded: np.ndarray, count: np.ndarray, start, horizontal: bool, step: int):
    """Follow a grid line from a reflex corner through the inside of the shape.

    Returns the reflex corner where the line leaves the inside (a good chord), or
    ``None`` if it hits a flat part of the outline.
    Lattice point ``(i, j)`` is the corner between cell rows ``i-1, i`` and cell
    columns ``j-1, j``; cell ``(r, c)`` of the shape is ``padded[r + 1, c + 1]``.
    """
    i, j = start
    while True:
        if horizontal:
            col = j if step > 0 else j - 1  # cell column crossed by this segment
            if not (padded[i, col + 1] and padded[i + 1, col + 1]):  # cells above and below
                return None
            j += step
        else:
            row = i if step > 0 else i - 1
            if not (padded[row + 1, j] and padded[row + 1, j + 1]):  # cells left and right
                return None
            i += step
        if count[i, j] == 4:  # still strictly inside
            continue
        return (i, j) if count[i, j] == 3 else None


def _crossings(horizontal: list, vertical: list) -> list[list[int]]:
    """For each horizontal chord, the vertical chords it crosses or touches."""
    return [
        [v for v, (j, i1, i2) in enumerate(vertical) if j1 <= j <= j2 and i1 <= i <= i2]
        for (i, j1, j2) in horizontal
    ]


def _matching(crosses: list[list[int]], n_vertical: int) -> list[int]:
    """Maximum bipartite matching: ``matched_to[v]`` = horizontal chord matched to v, or -1."""
    matched_to = [-1] * n_vertical

    def augment(h: int, seen: set) -> bool:
        for v in crosses[h]:
            if v not in seen:
                seen.add(v)
                if matched_to[v] == -1 or augment(matched_to[v], seen):
                    matched_to[v] = h
                    return True
        return False

    for h in range(len(crosses)):
        augment(h, set())
    return matched_to


def _max_non_crossing(horizontal: set, vertical: set) -> int:
    """Maximum number of chords with no two crossing (bipartite independent set)."""
    hs, vs = list(horizontal), list(vertical)
    matching = sum(h != -1 for h in _matching(_crossings(hs, vs), len(vs)))
    return len(hs) + len(vs) - matching


def non_crossing_chords(horizontal, vertical) -> tuple[list, list]:
    """A largest set of chords with no two crossing or touching (König's theorem).

    From the unmatched horizontal chords, follow alternating paths (any crossing from a
    horizontal chord, the matching back from a vertical one). The visited horizontal chords
    and the unvisited vertical ones form a maximum independent set.
    """
    hs, vs = sorted(horizontal), sorted(vertical)
    crosses = _crossings(hs, vs)
    matched_to = _matching(crosses, len(vs))
    matched_h = {h for h in matched_to if h != -1}
    seen_h = {h for h in range(len(hs)) if h not in matched_h}
    seen_v: set[int] = set()
    stack = list(seen_h)
    while stack:
        h = stack.pop()
        for v in crosses[h]:
            if v not in seen_v:
                seen_v.add(v)
                back = matched_to[v]
                if back != -1 and back not in seen_h:
                    seen_h.add(back)
                    stack.append(back)
    return ([hs[h] for h in sorted(seen_h)],
            [vs[v] for v in range(len(vs)) if v not in seen_v])


def good_chords(matrix) -> tuple[list, set, set]:
    """Reflex corners and good chords of a single piece without holes.

    Returns ``(reflex, horizontal, vertical)``: reflex corners as lattice points ``(i, j)``;
    horizontal chords as ``(i, j1, j2)`` (lattice row i, from column line j1 to j2) and
    vertical chords as ``(j, i1, i2)``.
    """
    m = np.asarray(matrix, dtype=bool)
    if not is_connected(m) or has_holes(m):
        raise ValueError("k_zero needs a single piece without holes")

    padded = np.pad(m, 1).astype(np.int8)
    tl, tr = padded[:-1, :-1], padded[:-1, 1:]  # the 4 cells around each lattice point
    bl, br = padded[1:, :-1], padded[1:, 1:]
    count = tl + tr + bl + br
    if ((count == 2) & (tl == br)).any():
        raise ValueError("Two parts of the shape touch only at a corner")

    reflex = [(int(i), int(j)) for i, j in np.argwhere(count == 3)]
    horizontal, vertical = set(), set()
    for i, j in reflex:
        empty_left = tl[i, j] == 0 or bl[i, j] == 0
        empty_top = tl[i, j] == 0 or tr[i, j] == 0
        end = _walk(padded, count, (i, j), True, 1 if empty_left else -1)
        if end is not None:
            horizontal.add((i, min(j, end[1]), max(j, end[1])))
        end = _walk(padded, count, (i, j), False, 1 if empty_top else -1)
        if end is not None:
            vertical.add((j, min(i, end[0]), max(i, end[0])))
    return reflex, horizontal, vertical


def k_zero(matrix) -> int:
    """Minimum number of disjoint rectangles whose union is exactly the 1s of ``matrix``.

    The 1s must form a single piece without holes.
    """
    reflex, horizontal, vertical = good_chords(matrix)
    return len(reflex) - _max_non_crossing(horizontal, vertical) + 1
