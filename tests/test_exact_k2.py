"""Tests for the exact k = 2 solver (guillotine cut)."""

import itertools

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import evaluate, solve
from rectapprox.solvers import exact_k1, exact_k2
from samplegen.io import load_samples
from samplegen.reference import reference_stairs

M = reference_stairs().M  # optimum for k = 2: error 3


def best_error_k2_by_pairs(m, weights=None) -> float:
    """Independent reference: every single rectangle and every disjoint pair, with evaluate."""
    n_rows, n_cols = m.shape
    rects = [R(r1, r2, c1, c2)
             for r1, r2 in itertools.combinations(range(n_rows + 1), 2)
             for c1, c2 in itertools.combinations(range(n_cols + 1), 2)]
    best = evaluate(m, [], weights).total
    for r in rects:
        best = min(best, evaluate(m, [r], weights).total)
    for a, b in itertools.combinations(rects, 2):
        if not a.overlaps(b):
            best = min(best, evaluate(m, [a, b], weights).total)
    return best


def test_reference_stairs():
    rects = exact_k2(M)
    assert len(rects) == 2 and not rects[0].overlaps(rects[1])
    assert evaluate(M, rects).total == 3


@pytest.mark.parametrize("weighted", [False, True])
def test_matches_brute_force_of_pairs(weighted):
    rng = np.random.default_rng(2)
    for _ in range(25):
        n_rows, n_cols = (int(v) for v in rng.integers(1, 5, size=2))
        m = rng.random((n_rows, n_cols)) < 0.6
        if not m.any():
            continue
        weights = rng.uniform(0.5, 5, size=m.shape) if weighted else None
        found = evaluate(m, exact_k2(m, weights), weights).total
        assert found == pytest.approx(best_error_k2_by_pairs(m, weights)), m.astype(int)


def test_rectangle_returns_a_single_rectangle():
    assert exact_k2(np.ones((4, 5))) == [R(0, 4, 0, 5)]  # tie with 2 pieces: fewer wins
    m = np.zeros((6, 6))
    m[1:4, 2:5] = 1
    assert exact_k2(m) == [R(1, 4, 2, 5)]


def test_two_blocks_need_two_rectangles():
    m = np.array([[1, 1, 0, 1, 1],
                  [1, 1, 0, 1, 1]])
    assert exact_k1(m) == [R(0, 2, 0, 5)]  # one rectangle has to cover the gap
    rects = exact_k2(m)
    assert sorted(rects, key=lambda r: r.c1) == [R(0, 2, 0, 2), R(0, 2, 3, 5)]
    assert evaluate(m, rects).total == 0


def test_never_worse_than_k1_and_exact_when_k_zero_at_most_2():
    for s in load_samples("samples/synthetic", level="mini"):
        e1 = evaluate(s.M, exact_k1(s.M)).total
        e2 = evaluate(s.M, exact_k2(s.M)).total
        assert e2 <= e1, s.name
        if s.k_zero <= 2:
            assert e2 == 0, s.name


def test_solve_k2():
    assert solve(M, 2) == solve(M, 2, method="exact") == exact_k2(M)
