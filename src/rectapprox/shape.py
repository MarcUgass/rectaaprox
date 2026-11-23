"""Shape checks on boolean matrices.

Connectivity is always 4-connectivity (up, down, left, right): two cells that only
touch at a corner are not connected.
"""

from collections import deque

import numpy as np

from rectapprox.rectangle import Rectangle

_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _as_bool(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {m.shape}")
    return m


def _flood(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Cells of ``mask`` reachable from ``start`` moving up/down/left/right."""
    n_rows, n_cols = mask.shape
    reached = np.zeros(mask.shape, dtype=bool)
    reached[start] = True
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _NEIGHBOURS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n_rows and 0 <= cc < n_cols and mask[rr, cc] and not reached[rr, cc]:
                reached[rr, cc] = True
                queue.append((rr, cc))
    return reached


def is_connected(matrix) -> bool:
    """True if the 1s form a single piece. A matrix without 1s is not connected."""
    m = _as_bool(matrix)
    ones = np.argwhere(m)
    if len(ones) == 0:
        return False
    reached = _flood(m, (int(ones[0][0]), int(ones[0][1])))
    return int(reached.sum()) == len(ones)


def has_holes(matrix) -> bool:
    """True if some 0 is enclosed by 1s (cannot reach the outside of the matrix)."""
    m = _as_bool(matrix)
    outside = ~np.pad(m, 1, constant_values=False)  # ring of 0s around the matrix
    reached = _flood(outside, (0, 0))
    return bool((outside & ~reached).any())


def touches_all_borders(matrix) -> bool:
    """True if there is at least one 1 in the first/last row and first/last column."""
    m = _as_bool(matrix)
    return bool(m[0].any() and m[-1].any() and m[:, 0].any() and m[:, -1].any())


def is_simple_module(matrix) -> bool:
    """True if the 1s form a single piece without holes (a simple rectilinear polygon)."""
    return is_connected(matrix) and not has_holes(matrix)


def bounding_box(matrix) -> Rectangle:
    """Smallest rectangle containing all the 1s (``M[box.slices]`` crops the margin)."""
    m = _as_bool(matrix)
    rows = np.flatnonzero(m.any(axis=1))
    cols = np.flatnonzero(m.any(axis=0))
    if rows.size == 0:
        raise ValueError("The matrix has no 1s")
    return Rectangle(int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
