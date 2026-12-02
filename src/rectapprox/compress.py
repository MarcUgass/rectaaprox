"""Preprocessing: merge consecutive identical rows and columns before solving.

Consecutive identical rows (and then columns) are merged into one, which weighs as much
as the rows (columns) it stands for. Any solver can run on the smaller matrix and its
rectangles are stretched back with :meth:`Compressed.expand`::

    c = compress(M)
    rects = c.expand(some_solver(c.matrix, k, c.weights))

or, in one call, ``solve_compressed(some_solver, M, k)``.

Why the optimum does not change: if some rectangles have an edge on the line between two
identical rows, moving all the edges on that line one row up changes the total gain by
``+D`` and moving them one row down by ``-D`` (up to a positive factor), because both rows
contribute the same gains. One of the two moves does not lose gain, and no overlap
appears (the rectangles that cross the line keep their columns; a rectangle one row high
may disappear, which leaves at most k). Repeating this, some optimal solution never cuts
between identical rows, and that solution exists in the compressed matrix too.

Weights: for now rows and columns are merged only when the cells have no weights or all
the same weight. With different weights the matrix is left as it is (merging is also
correct for proportional weights such as ``A = H·W``, to be added later).
"""

from dataclasses import dataclass

import numpy as np

from rectapprox.rectangle import Rectangle


@dataclass(frozen=True)
class Compressed:
    """A compressed problem and how to go back to the original matrix."""

    matrix: np.ndarray       # compressed 0/1 matrix
    weights: np.ndarray      # weight of each compressed cell (merged cells add up)
    row_lines: np.ndarray    # original row line of each compressed row line (len = rows + 1)
    col_lines: np.ndarray    # original column line of each compressed column line

    @property
    def merged(self) -> bool:
        """True if at least one row or column was merged."""
        return self.matrix.size < (self.row_lines[-1] * self.col_lines[-1])

    def expand(self, rects: list[Rectangle]) -> list[Rectangle]:
        """The same rectangles in the original matrix."""
        r, c = self.row_lines, self.col_lines
        return [Rectangle(int(r[x.r1]), int(r[x.r2]), int(c[x.c1]), int(c[x.c2])) for x in rects]


def _groups(lines_differ: np.ndarray) -> np.ndarray:
    """Original line where each group of identical consecutive rows starts, plus the end."""
    starts = np.flatnonzero(np.r_[True, lines_differ])
    return np.r_[starts, len(lines_differ) + 1]


def compress(matrix, weights=None) -> Compressed:
    """Merge consecutive identical rows, then consecutive identical columns.

    With ``weights`` that are not all equal nothing is merged (the result is the same
    matrix and weights), so callers can always use it.
    """
    m = np.asarray(matrix, dtype=bool)
    n_rows, n_cols = m.shape
    if weights is None:
        unit = 1.0
    else:
        a = np.asarray(weights, dtype=float)
        if not np.all(a == a.flat[0]):  # different weights: not handled yet, keep as is
            return Compressed(m, a, np.arange(n_rows + 1), np.arange(n_cols + 1))
        unit = float(a.flat[0])

    row_lines = _groups((m[1:] != m[:-1]).any(axis=1))
    m = m[row_lines[:-1]]
    col_lines = _groups((m[:, 1:] != m[:, :-1]).any(axis=0))
    m = m[:, col_lines[:-1]]
    sizes = np.outer(np.diff(row_lines), np.diff(col_lines))  # original cells per cell
    return Compressed(m, unit * sizes.astype(float), row_lines, col_lines)


def solve_compressed(solver, matrix, k: int, weights=None, **options) -> list[Rectangle]:
    """Run ``solver(matrix, k, weights, **options)`` on the compressed matrix and stretch
    its rectangles back. This is how every solver offers the option ``compress=True``.

    For an exact solver the optimum does not change. For a heuristic the solution is
    valid and its error is real, but it may differ from the one without compression (the
    search sees a different, smaller matrix).
    """
    small = compress(matrix, weights)
    return small.expand(solver(small.matrix, k, small.weights, **options))
