"""Tests for method="strips": best strip of every row or column, joined down to k."""

import numpy as np

from rectapprox import Rectangle, evaluate, solve
from rectapprox.ranges import best_range, best_ranges
from rectapprox.solvers import strips
from samplegen.io import load_samples
from samplegen.reference import reference_stairs

M = reference_stairs().M  # optimal errors: 6 (k=1), 3 (k=2), 2 (k=3)


def test_reference_stairs():
    assert [evaluate(M, strips(M, k)).total for k in (1, 2, 3)] == [6, 3, 2]


def test_join_recomputes_the_columns():
    # the two rows have different best strips (0:3 and 2:5); together the best is 0:5
    m = np.array([[1, 1, 1, 0, 1],
                  [1, 0, 1, 1, 1]], dtype=bool)
    assert strips(m, 1) == [Rectangle(0, 2, 0, 5)]


def test_stacked_by_columns_when_it_is_better():
    m = np.array([[1, 0, 1],
                  [1, 0, 1],
                  [1, 0, 1]], dtype=bool)
    assert set(strips(m, 2)) == {Rectangle(0, 3, 0, 1), Rectangle(0, 3, 2, 3)}


def test_equal_rows_give_one_rectangle_without_compression():
    assert strips(np.ones((4, 3), dtype=bool), 3, compress=False) == [Rectangle(0, 4, 0, 3)]


def test_valid_and_never_better_than_the_optimum():
    for s in load_samples("samples/synthetic", level="small"):
        for k in (1, 2, 3):
            rects = strips(s.M, k)
            assert len(rects) <= k
            # evaluate also checks that they are disjoint
            assert evaluate(s.M, rects).total >= evaluate(s.M, solve(s.M, k, method="exact")).total


def test_weights():
    rng = np.random.default_rng(2)
    for _ in range(50):
        m, w = rng.random((6, 7)) < 0.6, rng.integers(1, 5, (6, 7))
        for k in (1, 2, 3):
            best = evaluate(m, solve(m, k, w, method="exact"), w).total
            assert evaluate(m, solve(m, k, w, method="strips"), w).total >= best


def test_empty_module():
    assert strips(np.zeros((3, 4), dtype=bool), 2) == []


def test_best_range_is_the_best_of_every_pair():
    rng = np.random.default_rng(7)
    for _ in range(200):
        line = rng.integers(-3, 4, rng.integers(1, 9))
        band = np.concatenate([[0], np.cumsum(line)]).astype(float)
        pairs = [band[b] - band[a] for a in range(len(band)) for b in range(a + 1, len(band))]
        for lo, hi, gain in (best_range(band), [v[0] for v in best_ranges(band[None])]):
            assert lo < hi and gain == band[hi] - band[lo] == max(pairs)
