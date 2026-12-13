"""Shape builders for synthetic samples (samples/synthetic/README.md, section 3).

Every builder returns a boolean matrix whose 1s are a single piece, without holes,
touching the 4 borders (rules 1-3 in section 1 there). Realism limits (minimum thickness and
fill) are applied where they make sense; see ``realism_problems``.
"""

import math
import re
from itertools import accumulate

import numpy as np

from rectapprox import Rectangle, bounding_box, has_holes, is_connected, touches_all_borders

from samplegen.config import (
    CUT_EDGE_FREE, CUT_FRACTION, MIN_FILL, MIN_THICKNESS, MIN_THICKNESS_FRACTION,
    NOTCH_MAX_DEPTH,
)
from rectapprox.kzero import k_zero

MAX_ATTEMPTS = 10_000


# --- Rules -----------------------------------------------------------------------------

def is_valid_shape(m: np.ndarray) -> bool:
    """Common rules 1-3: a single piece, no holes, touches the 4 borders."""
    return is_connected(m) and not has_holes(m) and touches_all_borders(m)


def min_thickness(side: int) -> int:
    """Minimum width of arms and notches for a side of ``side`` cells."""
    return max(MIN_THICKNESS, math.ceil(MIN_THICKNESS_FRACTION * side))


def _row_runs(m: np.ndarray) -> np.ndarray:
    """For every cell, length of the horizontal run of 1s it belongs to (0 for 0s)."""
    runs = np.zeros(m.shape, dtype=int)
    for r in range(m.shape[0]):
        c = 0
        while c < m.shape[1]:
            if not m[r, c]:
                c += 1
                continue
            start = c
            while c < m.shape[1] and m[r, c]:
                c += 1
            runs[r, start:c] = c - start
    return runs


def thin_cells(m: np.ndarray) -> np.ndarray:
    """1-cells in a horizontal or vertical run shorter than the minimum thickness."""
    horizontal = _row_runs(m)
    vertical = _row_runs(m.T).T
    return m & ((horizontal < min_thickness(m.shape[1])) | (vertical < min_thickness(m.shape[0])))


def fill(m: np.ndarray) -> float:
    """Share of the window occupied by the module."""
    return float(m.mean())


def _randint(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Random integer in [lo, hi], both included."""
    return int(rng.integers(lo, hi + 1))


def _partition(rng: np.random.Generator, total: int, parts: int, min_part: int) -> list[int]:
    """Split [0, total) into ``parts`` random pieces of at least ``min_part``.

    Returns the boundaries: [0, b1, ..., total].
    """
    extra = total - parts * min_part
    if extra < 0:
        raise ValueError(f"Cannot split {total} into {parts} parts of at least {min_part}")
    cuts = sorted(int(v) for v in rng.integers(0, extra + 1, size=parts - 1))
    sizes = [min_part + b - a for a, b in zip([0] + cuts, cuts + [extra])]
    return list(accumulate(sizes, initial=0))


# --- Named families, drawn in a canonical orientation of h rows x w columns -------------
# Each one splits rows and columns into pieces (bars, arms, gaps) of minimum thickness.

def _rect(h, w, rng):
    return np.ones((h, w), dtype=bool)


def _l_shape(h, w, rng):
    _, a, _ = _partition(rng, h, 2, min_thickness(h))
    _, b, _ = _partition(rng, w, 2, min_thickness(w))
    m = np.ones((h, w), dtype=bool)
    Rectangle(0, a, b, w).paint(m, False)
    return m


def _t_shape(h, w, rng):
    _, bar, _ = _partition(rng, h, 2, min_thickness(h))
    _, s1, s2, _ = _partition(rng, w, 3, min_thickness(w))
    m = np.zeros((h, w), dtype=bool)
    Rectangle(0, bar, 0, w).paint(m)
    Rectangle(bar, h, s1, s2).paint(m)
    return m


def _z_shape(h, w, rng):
    _, split, _ = _partition(rng, h, 2, min_thickness(h))
    _, x1, x2, _ = _partition(rng, w, 3, min_thickness(w))  # the bars share columns x1..x2-1
    m = np.zeros((h, w), dtype=bool)
    Rectangle(0, split, 0, x2).paint(m)
    Rectangle(split, h, x1, w).paint(m)
    return m


def _u_shape(h, w, rng):
    _, depth, _ = _partition(rng, h, 2, min_thickness(h))
    _, n1, n2, _ = _partition(rng, w, 3, min_thickness(w))
    m = np.ones((h, w), dtype=bool)
    Rectangle(0, depth, n1, n2).paint(m, False)
    return m


def _h_shape(h, w, rng):
    _, left, right, _ = _partition(rng, w, 3, min_thickness(w))
    _, r1, r2, _ = _partition(rng, h, 3, min_thickness(h))
    m = np.zeros((h, w), dtype=bool)
    Rectangle(0, h, 0, left).paint(m)
    Rectangle(0, h, right, w).paint(m)
    Rectangle(r1, r2, left, right).paint(m)
    return m


def _cross(h, w, rng):
    _, r1, r2, _ = _partition(rng, h, 3, min_thickness(h))
    _, c1, c2, _ = _partition(rng, w, 3, min_thickness(w))
    m = np.zeros((h, w), dtype=bool)
    Rectangle(r1, r2, 0, w).paint(m)
    Rectangle(0, h, c1, c2).paint(m)
    return m


def _e_shape(h, w, rng):
    _, spine, _ = _partition(rng, w, 2, min_thickness(w))
    _, a1, m1, m2, b1, _ = _partition(rng, h, 5, min_thickness(h))
    m = np.zeros((h, w), dtype=bool)
    Rectangle(0, h, 0, spine).paint(m)
    for r1, r2 in ((0, a1), (m1, m2), (b1, h)):
        Rectangle(r1, r2, spine, w).paint(m)
    return m


def _stairs(h, w, steps, rng):
    rows = _partition(rng, h, steps, 1)  # 1-cell steps are realistic
    widths = _partition(rng, w, steps, 1)[1:]  # strictly increasing, last = w
    m = np.zeros((h, w), dtype=bool)
    for i in range(steps):
        Rectangle(rows[i], rows[i + 1], 0, widths[i]).paint(m)
    return m


# name: (builder, row pieces, column pieces, k_zero), canonical orientation
FAMILIES = {
    "rect": (_rect, 1, 1, 1),
    "L": (_l_shape, 2, 2, 2),
    "T": (_t_shape, 2, 3, 2),
    "Z": (_z_shape, 2, 3, 2),
    "U": (_u_shape, 2, 3, 3),
    "H": (_h_shape, 3, 3, 3),
    "cross": (_cross, 3, 3, 3),
    "E": (_e_shape, 5, 2, 4),
}

_PARAMETRIC = re.compile(r"^(stairs|free|kzero|cutnotch|cut)(\d+)$")


def parse_shape(shape: str) -> tuple[str, int | None]:
    """Split a shape name into kind and parameter: 'cut3' -> ('cut', 3), 'L' -> ('L', None)."""
    if shape in FAMILIES:
        return shape, None
    match = _PARAMETRIC.match(shape)
    if not match:
        raise ValueError(f"Unknown shape {shape!r}")
    return match.group(1), int(match.group(2))


def expected_k_zero(shape: str) -> int | None:
    """k_zero known in advance (named families, stairs, kzero); None otherwise."""
    kind, param = parse_shape(shape)
    if kind in FAMILIES:
        return FAMILIES[kind][3]
    return param if kind in ("stairs", "kzero") else None


def _canonical_fits(shape: str, h: int, w: int) -> bool:
    kind, param = parse_shape(shape)
    if kind == "stairs":
        return h >= param and w >= param
    _, row_pieces, col_pieces, _ = FAMILIES[kind]
    if kind == "rect":
        return True
    return h >= row_pieces * min_thickness(h) and w >= col_pieces * min_thickness(w)


def _canonical_builder(shape: str):
    kind, param = parse_shape(shape)
    if kind == "stairs":
        return lambda h, w, rng: _stairs(h, w, param, rng)
    if kind in FAMILIES:
        return FAMILIES[kind][0]
    raise ValueError(f"{shape!r} is not a named family")


def _orientations(shape: str, n_rows: int, n_cols: int) -> list[int]:
    """Rotations (quarter turns) for which the canonical shape fits in n_rows x n_cols."""
    turns = []
    for k in range(4):
        h, w = (n_rows, n_cols) if k % 2 == 0 else (n_cols, n_rows)
        if _canonical_fits(shape, h, w):
            turns.append(k)
    return turns


def fits(shape: str, n_rows: int, n_cols: int) -> bool:
    """True if ``shape`` can be generated in an n_rows x n_cols matrix."""
    kind, _ = parse_shape(shape)
    if kind == "kzero":
        return True  # its size is decided while building it
    if kind in ("free", "cut", "cutnotch"):
        return n_rows >= 2 * min_thickness(n_rows) and n_cols >= 2 * min_thickness(n_cols)
    return bool(_orientations(shape, n_rows, n_cols))


def make_named(shape: str, n_rows: int, n_cols: int, rng: np.random.Generator) -> np.ndarray:
    """Named family or stairs, with random sizes, rotation and mirror."""
    options = _orientations(shape, n_rows, n_cols)
    if not options:
        raise ValueError(f"{shape!r} does not fit in {n_rows}x{n_cols}")
    turns = int(rng.choice(options))
    h, w = (n_rows, n_cols) if turns % 2 == 0 else (n_cols, n_rows)
    m = np.rot90(_canonical_builder(shape)(h, w, rng), turns)
    if rng.random() < 0.5:
        m = np.fliplr(m)
    return np.ascontiguousarray(m)


# --- Notches (free and cutnotch shapes) -------------------------------------------------

def _random_notch(n_rows: int, n_cols: int, rng: np.random.Generator) -> Rectangle | None:
    """Rectangle of 0s starting at a border, at a corner or in the middle of a side.

    Width, depth and the parts left beside it are at least the minimum thickness, and
    it goes at most NOTCH_MAX_DEPTH into the shape.
    """
    side = int(rng.integers(4))  # 0 top, 1 bottom, 2 left, 3 right
    along, across = (n_cols, n_rows) if side < 2 else (n_rows, n_cols)
    t_along, t_across = min_thickness(along), min_thickness(across)
    max_depth = max(t_across, int(NOTCH_MAX_DEPTH * across))
    if max_depth > across - t_across:
        return None
    depth = _randint(rng, t_across, max_depth)
    middle = rng.random() < 0.5 and along >= 3 * t_along
    if middle:
        width = _randint(rng, t_along, along - 2 * t_along)
        start = _randint(rng, t_along, along - t_along - width)
    else:
        if along < 2 * t_along:
            return None
        width = _randint(rng, t_along, along - t_along)
        start = 0 if rng.random() < 0.5 else along - width
    end = start + width
    if side == 0:
        return Rectangle(0, depth, start, end)
    if side == 1:
        return Rectangle(n_rows - depth, n_rows, start, end)
    if side == 2:
        return Rectangle(start, end, 0, depth)
    return Rectangle(start, end, n_cols - depth, n_cols)


def _add_notch(m: np.ndarray, rng: np.random.Generator, keep_thick: bool) -> np.ndarray | None:
    """Try once to cut a notch; return the new shape if it is still valid, else None."""
    notch = _random_notch(*m.shape, rng)
    if notch is None:
        return None
    trial = m.copy()
    notch.paint(trial, False)
    if trial.sum() == m.sum() or fill(trial) < MIN_FILL or not is_valid_shape(trial):
        return None
    if keep_thick and thin_cells(trial).any():
        return None
    return trial


def make_free(n_rows: int, n_cols: int, notches: int, rng: np.random.Generator) -> np.ndarray:
    """Full matrix with ``notches`` notches; each one must keep the rules and realism limits.

    If the shape cannot accept another notch (stuck), it starts again from the full matrix.
    """
    for _ in range(MAX_ATTEMPTS // 100):
        m = np.ones((n_rows, n_cols), dtype=bool)
        placed = 0
        for _ in range(100):
            trial = _add_notch(m, rng, keep_thick=True)
            if trial is not None:
                m, placed = trial, placed + 1
                if placed == notches:
                    return m
    raise RuntimeError(f"Could not place {notches} notches in {n_rows}x{n_cols}")


# --- cut shapes: rectangle with corners cut by diagonals of random slope --------------

def _cut_lengths(rng: np.random.Generator, corners: list[int]) -> dict:
    """Share of the horizontal (a) and vertical (b) side taken by each corner cut.

    Corners: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right. Two cuts on the
    same side are shrunk together so that CUT_EDGE_FREE of the side stays untouched.
    """
    a = {c: rng.uniform(*CUT_FRACTION) for c in corners}
    b = {c: rng.uniform(*CUT_FRACTION) for c in corners}
    limit = 1 - CUT_EDGE_FREE
    for lengths, pairs in ((a, ((0, 1), (2, 3))), (b, ((0, 2), (1, 3)))):
        for c1, c2 in pairs:  # corners sharing a side
            total = lengths.get(c1, 0) + lengths.get(c2, 0)
            if total > limit:
                for c in (c1, c2):
                    if c in lengths:
                        lengths[c] *= limit / total
    return {c: (a[c], b[c]) for c in corners}


def _cut_corners(h: int, w: int, n_corners: int, rng: np.random.Generator) -> np.ndarray:
    """Rectangle with ``n_corners`` corners cut by straight diagonals, then pixelated.

    A cell is removed when its centre lies on the corner side of the diagonal.
    """
    rows, cols = np.mgrid[0:h, 0:w] + 0.5  # cell centres
    corners = sorted(int(c) for c in rng.choice(4, size=n_corners, replace=False))
    m = np.ones((h, w), dtype=bool)
    for corner, (fa, fb) in _cut_lengths(rng, corners).items():
        x = (w - cols) if corner in (1, 3) else cols  # distance from the corner's side
        y = (h - rows) if corner in (2, 3) else rows
        cut = x / (fa * w) + y / (fb * h) < 1
        if not cut.any():
            return None  # this cut is too small to remove a cell
        m &= ~cut
    return m


def make_cut(n_rows: int, n_cols: int, corners: int, rng: np.random.Generator,
             notch: bool = False) -> np.ndarray:
    """Pixelated convex polygon (``corners`` corners cut in diagonal), optionally with a notch."""
    for _ in range(MAX_ATTEMPTS):
        m = _cut_corners(n_rows, n_cols, corners, rng)
        if m is None or fill(m) < MIN_FILL or not is_valid_shape(m):
            continue
        if notch:
            for _ in range(50):
                trial = _add_notch(m, rng, keep_thick=False)
                if trial is not None:
                    return trial
            continue
        return m
    raise RuntimeError(f"Could not build a cut{corners} shape in {n_rows}x{n_cols}")


# --- kzero shapes: k touching rectangles, then check that k are really needed ---------

def _overlapping_interval(a1, a2, n, min_len, cap, rng) -> tuple[int, int] | None:
    """Random [b1, b2) inside [0, n), min_len <= length <= cap, sharing a unit with [a1, a2)."""
    b1 = _randint(rng, max(0, a1 - cap + 1), a2 - 1)
    lo, hi = max(b1 + min_len, a1 + 1), min(n, b1 + cap)
    if lo > hi:
        return None
    return b1, _randint(rng, lo, hi)


def _neighbour(base: Rectangle, n_rows, n_cols, t_r, t_c, cap_r, cap_c, rng) -> Rectangle | None:
    """Random rectangle (at least t_r x t_c) sharing part of a side with ``base``."""
    side = int(rng.integers(4))  # 0 right, 1 left, 2 below, 3 above
    if side in (0, 1):
        space = n_cols - base.c2 if side == 0 else base.c1
        if space < t_c:
            return None
        length = _randint(rng, t_c, min(cap_c, space))
        c1, c2 = (base.c2, base.c2 + length) if side == 0 else (base.c1 - length, base.c1)
        rows = _overlapping_interval(base.r1, base.r2, n_rows, t_r, cap_r, rng)
        return None if rows is None else Rectangle(rows[0], rows[1], c1, c2)
    space = n_rows - base.r2 if side == 2 else base.r1
    if space < t_r:
        return None
    length = _randint(rng, t_r, min(cap_r, space))
    r1, r2 = (base.r2, base.r2 + length) if side == 2 else (base.r1 - length, base.r1)
    cols = _overlapping_interval(base.c1, base.c2, n_cols, t_c, cap_c, rng)
    return None if cols is None else Rectangle(r1, r2, cols[0], cols[1])


def _touching_rectangles(k, n_rows, n_cols, rng) -> list[Rectangle] | None:
    t_r, t_c = min_thickness(n_rows), min_thickness(n_cols)
    cap_r = max(t_r, math.ceil(n_rows / math.sqrt(k)))  # more rectangles -> smaller ones
    cap_c = max(t_c, math.ceil(n_cols / math.sqrt(k)))
    h, w = _randint(rng, t_r, min(cap_r, n_rows)), _randint(rng, t_c, min(cap_c, n_cols))
    r1, c1 = _randint(rng, 0, n_rows - h), _randint(rng, 0, n_cols - w)
    rects = [Rectangle(r1, r1 + h, c1, c1 + w)]
    for _ in range(50 * k):
        if len(rects) == k:
            return rects
        base = rects[int(rng.integers(len(rects)))]
        new = _neighbour(base, n_rows, n_cols, t_r, t_c, cap_r, cap_c, rng)
        if new is not None and not any(new.overlaps(r) for r in rects):
            rects.append(new)
    return rects if len(rects) == k else None


def make_kzero(k: int, min_size: int, max_size: int, rng: np.random.Generator) -> np.ndarray:
    """Shape that needs exactly ``k`` rectangles, with both sides in [min_size, max_size]."""
    for _ in range(MAX_ATTEMPTS):
        n_rows, n_cols = _randint(rng, min_size, max_size), _randint(rng, min_size, max_size)
        rects = _touching_rectangles(k, n_rows, n_cols, rng)
        if rects is None:
            continue
        m = np.zeros((n_rows, n_cols), dtype=bool)
        for r in rects:
            r.paint(m)
        m = m[bounding_box(m).slices]  # crop: the shape must touch the 4 borders
        if not (min_size <= m.shape[0] <= max_size and min_size <= m.shape[1] <= max_size):
            continue
        if fill(m) < MIN_FILL or has_holes(m) or thin_cells(m).any():
            continue
        if k_zero(m) == k:
            return np.ascontiguousarray(m)
    raise RuntimeError(f"Could not build a kzero{k} shape of size {min_size}-{max_size}")


# --- Realism check used by the validation ---------------------------------------------

def realism_problems(shape: str, m: np.ndarray) -> list[str]:
    """Realism limits of each kind of shape (empty list if they are met)."""
    kind, _ = parse_shape(shape)
    found = []
    if kind in ("free", "kzero", "cut", "cutnotch") and fill(m) < MIN_FILL:
        found.append(f"Fill {fill(m):.0%} below {MIN_FILL:.0%}")
    thick_kinds = set(FAMILIES) - {"rect"} | {"free", "kzero"}
    if kind in thick_kinds and thin_cells(m).any():
        found.append("Arms or notches thinner than the minimum thickness")
    return found
