"""Tests for rectapprox.SummedAreaTable: it must agree with evaluate."""

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import SummedAreaTable, evaluate
from samplegen.reference import reference_stairs

M = reference_stairs().M  # 9x9 staircase, 25 ones


def test_small_example():
    m = np.array([[0, 1, 1, 0],
                  [1, 1, 1, 0],
                  [1, 1, 1, 1],
                  [0, 1, 0, 0]])
    sat = SummedAreaTable(m)
    assert sat.module_weight == 10
    assert sat.gain(R(1, 3, 1, 3)) == 4  # central 2x2 block: 4 ones, 0 zeros
    assert sat.gain(R(0, 4, 0, 4)) == 10 - 6  # whole matrix: 10 ones, 6 zeros
    assert sat.gain(R(3, 4, 2, 4)) == -2  # bottom-right corner: 2 zeros


@pytest.mark.parametrize(
    "rects, total",
    [
        ([], 25),
        ([R(1, 7, 1, 5)], 7),
        ([R(1, 6, 1, 6)], 6),
        ([R(1, 5, 1, 6), R(5, 8, 1, 3)], 3),
        ([R(1, 5, 1, 6), R(5, 7, 1, 3), R(7, 8, 1, 2)], 2),
    ],
)
def test_known_errors_of_reference_stairs(rects, total):
    assert SummedAreaTable(M).error(rects) == total


def random_rectangle(rng, n_rows, n_cols) -> R:
    r1, r2 = sorted(rng.choice(n_rows + 1, size=2, replace=False))
    c1, c2 = sorted(rng.choice(n_cols + 1, size=2, replace=False))
    return R(int(r1), int(r2), int(c1), int(c2))


@pytest.mark.parametrize("weighted", [False, True])
def test_agrees_with_evaluate_on_random_rectangles(weighted):
    rng = np.random.default_rng(0)
    for _ in range(50):
        n_rows, n_cols = (int(v) for v in rng.integers(1, 15, size=2))
        m = rng.random((n_rows, n_cols)) < 0.5
        if not m.any():
            continue
        weights = rng.uniform(0.5, 10, size=m.shape) if weighted else None
        sat = SummedAreaTable(m, weights)
        for _ in range(40):
            r = random_rectangle(rng, n_rows, n_cols)
            assert sat.error([r]) == pytest.approx(evaluate(m, [r], weights).total)


def test_gain_bounds_matches_gain():
    sat = SummedAreaTable(M)
    assert sat.gain_bounds(1, 6, 1, 6) == sat.gain(R(1, 6, 1, 6))


def test_rectangle_outside_the_matrix_raises():
    with pytest.raises(ValueError, match="does not fit"):
        SummedAreaTable(M).gain(R(5, 10, 0, 3))
