"""Shared helpers for the tests: small random modules (one piece, no holes)."""

import numpy as np

from rectapprox import is_simple_module, k_zero


def _random_module(rng, n_rows: int, n_cols: int) -> np.ndarray:
    """A full rectangle with rectangular notches cut from the borders and staircases cut
    from the corners (it may not be a valid module: the caller checks)."""
    m = np.ones((n_rows, n_cols), dtype=bool)
    for _ in range(int(rng.integers(0, 4))):  # notches from a side
        side = int(rng.integers(4))
        long_side = n_cols if side < 2 else n_rows
        short_side = n_rows if side < 2 else n_cols
        start = int(rng.integers(0, long_side - 1))
        end = int(rng.integers(start + 1, long_side + 1))
        depth = int(rng.integers(1, max(2, short_side // 2 + 1)))
        if side == 0:
            m[:depth, start:end] = False
        elif side == 1:
            m[n_rows - depth:, start:end] = False
        elif side == 2:
            m[start:end, :depth] = False
        else:
            m[start:end, n_cols - depth:] = False
    for _ in range(int(rng.integers(0, 3))):  # a staircase from a corner
        steps = int(rng.integers(1, 4))
        depth = 0
        flip_rows, flip_cols = bool(rng.integers(2)), bool(rng.integers(2))
        view = m[::-1 if flip_rows else 1, ::-1 if flip_cols else 1]
        row = 0
        for _ in range(steps):
            height = int(rng.integers(1, max(2, n_rows // 3)))
            depth += int(rng.integers(1, max(2, n_cols // 4)))
            view[row:row + height, :depth] = False
            row += height
    return m


def random_modules(count: int, min_size: int = 4, max_size: int = 7, seed: int = 0) -> list[np.ndarray]:
    """``count`` different valid modules with sides in [min_size, max_size].

    Valid: one piece, no holes, at least half of the window filled and a computable k_zero
    (no parts touching only at a corner). Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    found, seen = [], set()
    while len(found) < count:
        n_rows, n_cols = (int(v) for v in rng.integers(min_size, max_size + 1, size=2))
        m = _random_module(rng, n_rows, n_cols)
        key = (m.shape, m.tobytes())
        if key in seen or m.mean() < 0.5 or not is_simple_module(m):
            continue
        try:
            k_zero(m)
        except ValueError:
            continue
        seen.add(key)
        found.append(m)
    return found
