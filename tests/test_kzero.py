"""Tests for rectapprox.kzero: the formula against hand-checked shapes and brute force."""

import numpy as np
import pytest

from rectapprox.kzero import k_zero


def grid(*rows: str) -> np.ndarray:
    return np.array([[ch == "#" for ch in row] for row in rows])


def brute_force_k_zero(m: np.ndarray) -> int:
    """Exact minimum by trying every tiling (only for tiny shapes)."""
    m = np.asarray(m, dtype=bool)
    n_rows, n_cols = m.shape
    covered = np.zeros_like(m)
    best = [int(m.sum())]

    def search(count: int) -> None:
        if count >= best[0]:
            return
        free = np.argwhere(m & ~covered)
        if len(free) == 0:
            best[0] = count
            return
        r, c = free[0]  # first free cell: must be the top-left corner of its rectangle
        width = 0
        while c + width < n_cols and m[r, c + width] and not covered[r, c + width]:
            width += 1
        for w in range(width, 0, -1):
            height = 0
            while (
                r + height < n_rows
                and m[r + height, c:c + w].all()
                and not covered[r + height, c:c + w].any()
            ):
                height += 1
            for h in range(height, 0, -1):
                covered[r:r + h, c:c + w] = True
                search(count + 1)
                covered[r:r + h, c:c + w] = False

    search(0)
    return best[0]


REFERENCE_STAIRS = grid(
    ".........",
    ".#####...",
    ".#####...",
    ".#####...",
    ".####....",
    ".###.....",
    ".##......",
    ".#.......",
    ".........",
)


@pytest.mark.parametrize(
    "shape, expected",
    [
        (grid("###", "###"), 1),                                  # rect
        (grid("#..", "###"), 2),                                  # L
        (grid("###", ".#."), 2),                                  # T
        (grid("##.", ".##"), 2),                                  # Z
        (grid("#.#", "###"), 3),                                  # U
        (grid("#.#", "###", "#.#"), 3),                           # H
        (grid(".#.", "###", ".#."), 3),                           # cross
        (grid("##", "#.", "##", "#.", "##"), 4),                  # E
        (grid("#..", "##.", "###"), 3),                           # stairs3
        (REFERENCE_STAIRS, 5),                                    # 5 steps with a margin
    ],
)
def test_known_shapes(shape, expected):
    assert k_zero(shape) == expected
    assert brute_force_k_zero(shape) == expected


def test_matches_brute_force_on_random_shapes():
    from samplegen.shapes import make_cut, make_free

    rng = np.random.default_rng(0)
    for i in range(150):
        n_rows, n_cols = (int(v) for v in rng.integers(4, 7, size=2))
        try:
            if i % 2:
                m = make_free(n_rows, n_cols, int(rng.integers(1, 3)), rng)
            else:
                m = make_cut(n_rows, n_cols, int(rng.integers(1, 5)), rng, notch=bool(i % 4))
        except RuntimeError:  # some small sizes cannot hold the shape
            continue
        assert k_zero(m) == brute_force_k_zero(m), m.astype(int)


def test_shape_with_hole_raises():
    with pytest.raises(ValueError):
        k_zero(grid("###", "#.#", "###"))


def test_two_pieces_raise():
    with pytest.raises(ValueError):
        k_zero(grid("#.#"))
