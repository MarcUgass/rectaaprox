"""Cut a shape into rectangles along chords: the fewest pieces (``k_zero``) when possible.

1. Draw a largest set of good chords that do not cross (segments inside the shape joining
   two reflex corners, see ``rectapprox.kzero``): each one removes two reflex corners.
2. From every other reflex corner, cut straight (horizontally) until the cut reaches the
   outline or an earlier cut: each cut removes one more corner. All these cuts are drawn
   in one pass, and the pieces are labelled once.

Every chord and every cut splits one piece in two, so a single piece without holes ends
up with exactly ``1 + g + (r - 2g) = r - g + 1 = k_zero`` rectangles, the minimum. Other
shapes (several pieces, holes) skip step 1, and a safety loop keeps cutting any piece that
is still not a rectangle: they end up covered exactly, maybe with more pieces than needed.
"""

from collections import deque

import numpy as np

from rectapprox.kzero import good_chords, non_crossing_chords


def chord_partition(matrix) -> list[tuple[int, int, int, int]]:
    """Disjoint rectangles ``(r1, r2, c1, c2)`` whose union is exactly the 1s of ``matrix``."""
    m = np.asarray(matrix, dtype=bool)
    n_rows, n_cols = m.shape
    # cut_h[i, c]: the edge between cells (i-1, c) and (i, c) is cut (i = 1 .. n_rows-1)
    # cut_v[r, j]: the edge between cells (r, j-1) and (r, j) is cut (j = 1 .. n_cols-1)
    cut_h = np.zeros((n_rows + 1, n_cols), dtype=bool)
    cut_v = np.zeros((n_rows, n_cols + 1), dtype=bool)
    try:
        _, horizontal, vertical = good_chords(m)
    except ValueError:  # not a single piece without holes: no chords, only step 2
        horizontal, vertical = set(), set()
    hs, vs = non_crossing_chords(horizontal, vertical)
    ends = set()
    for i, j1, j2 in hs:
        cut_h[i, j1:j2] = True
        ends |= {(i, j1), (i, j2)}
    for j, i1, i2 in vs:
        cut_v[i1:i2, j] = True
        ends |= {(i1, j), (i2, j)}
    _cut_from_reflex_corners(m, cut_h, cut_v, ends)

    while True:  # one pass for a simple shape; more only for holes or several pieces
        labels, n_pieces = _label(m, cut_h, cut_v)
        changed = False
        for piece in range(1, n_pieces + 1):
            if _cut_one_corner(labels == piece, cut_h):
                changed = True
        if not changed:
            return _rectangles(labels, n_pieces)


def _cut_from_reflex_corners(m, cut_h, cut_v, done: set) -> None:
    """One horizontal cut from every reflex corner not in ``done`` (the chord ends).

    Lattice point (i, j) lies between cell rows i-1, i and cell columns j-1, j. The cut walks
    away from the empty cell along lattice row i and stops at the outline, at an edge that
    is already cut, or right after reaching a vertical cut.
    """
    n_cols = m.shape[1]
    p = np.pad(m, 1)
    tl, tr, bl, br = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    reflex = (tl.astype(np.int8) + tr + bl + br) == 3
    for i, j in np.argwhere(reflex):
        if (i, j) in done:
            continue
        step = 1 if not (tl[i, j] and bl[i, j]) else -1   # the empty cell is on the left
        c = j if step > 0 else j - 1
        while 0 <= c < n_cols and m[i - 1, c] and m[i, c] and not cut_h[i, c]:
            cut_h[i, c] = True
            point = c + 1 if step > 0 else c   # lattice column reached after this edge
            if cut_v[i - 1, point] or cut_v[i, point]:
                break
            c += step


def _label(m, cut_h, cut_v) -> tuple[np.ndarray, int]:
    """Pieces of the 1s (4-connected, not crossing a cut edge), labelled 1, 2, ..."""
    n_rows, n_cols = m.shape
    labels = np.zeros(m.shape, dtype=int)
    count = 0
    for start in zip(*np.nonzero(m)):
        if labels[start]:
            continue
        count += 1
        labels[start] = count
        queue = deque([start])
        while queue:
            r, c = queue.popleft()
            steps = []
            if r > 0 and not cut_h[r, c]:
                steps.append((r - 1, c))
            if r + 1 < n_rows and not cut_h[r + 1, c]:
                steps.append((r + 1, c))
            if c > 0 and not cut_v[r, c]:
                steps.append((r, c - 1))
            if c + 1 < n_cols and not cut_v[r, c + 1]:
                steps.append((r, c + 1))
            for cell in steps:
                if m[cell] and not labels[cell]:
                    labels[cell] = count
                    queue.append(cell)
    return labels, count


def _cut_one_corner(piece: np.ndarray, cut_h: np.ndarray) -> bool:
    """If ``piece`` is not a rectangle, add at least one new cut edge inside it.

    First choice: a horizontal cut from one of its reflex corners. A cut only counts if it
    adds a new edge (around a hole a cut can leave a "slit" that does not split the piece,
    and the same corner shows up again). If no corner helps, cut between two rows: where
    the rows differ, else anywhere. Every call adds an edge, so the loop always ends.
    """
    rows, cols = np.nonzero(piece)
    r1, r2, c1, c2 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    if len(rows) == (r2 - r1) * (c2 - c1):
        return False
    p = np.pad(piece, 1)
    tl, tr, bl, br = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    # lattice point (i, j) lies between cell rows i-1, i and cell columns j-1, j
    for i, j in np.argwhere((tl.astype(int) + tr + bl + br) == 3):
        step = 1 if not (tl[i, j] and bl[i, j]) else -1   # walk away from the empty cell
        c = j if step > 0 else j - 1
        new = []
        while 0 <= c < piece.shape[1] and piece[i - 1, c] and piece[i, c]:
            if not cut_h[i, c]:
                new.append(c)
            c += step
        if new:
            cut_h[i, new] = True
            return True
    for only_where_rows_differ in (True, False):
        for i in range(r1 + 1, r2):
            if only_where_rows_differ and (piece[i - 1] == piece[i]).all():
                continue
            free = piece[i - 1] & piece[i] & ~cut_h[i]
            if free.any():
                cut_h[i, free] = True
                return True
    # no uncut edge between rows: the piece is one row, and a connected row is a rectangle
    raise AssertionError("a piece that is not a rectangle has no place to cut")


def _rectangles(labels: np.ndarray, n_pieces: int) -> list[tuple[int, int, int, int]]:
    rects = []
    for piece in range(1, n_pieces + 1):
        rows, cols = np.nonzero(labels == piece)
        rects.append((int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1))
    return rects
