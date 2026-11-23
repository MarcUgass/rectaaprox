"""Tests for the solvers and the solve() entry point."""

import itertools

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import evaluate, solve
from rectapprox.solvers import exact_k1
from samplegen.io import load_samples
from samplegen.reference import reference_stairs

M = reference_stairs().M  # 9x9 staircase, 25 ones; optimum for k = 1 is error 6


def best_error_k1_by_evaluate(m, weights=None) -> float:
    """Independent reference: try every rectangle with evaluate (no summed-area table)."""
    n_rows, n_cols = m.shape
    best = evaluate(m, [], weights).total
    for r1, r2 in itertools.combinations(range(n_rows + 1), 2):
        for c1, c2 in itertools.combinations(range(n_cols + 1), 2):
            best = min(best, evaluate(m, [R(r1, r2, c1, c2)], weights).total)
    return best


def test_reference_stairs():
    rects = exact_k1(M)
    assert rects == [R(1, 6, 1, 6)]  # the unique optimum
    assert evaluate(M, rects).total == 6


@pytest.mark.parametrize("weighted", [False, True])
def test_matches_exhaustive_search_with_evaluate(weighted):
    rng = np.random.default_rng(1)
    for _ in range(25):
        n_rows, n_cols = (int(v) for v in rng.integers(1, 7, size=2))
        m = rng.random((n_rows, n_cols)) < 0.6
        if not m.any():
            continue
        weights = rng.uniform(0.5, 5, size=m.shape) if weighted else None
        found = evaluate(m, exact_k1(m, weights), weights).total
        assert found == pytest.approx(best_error_k1_by_evaluate(m, weights))


def test_weights_can_change_the_answer():
    m = np.array([[1, 1, 0, 1, 1]])
    assert exact_k1(m) == [R(0, 1, 0, 5)]  # covering the gap costs 1, saves 2
    heavy_gap = np.array([[1.0, 1.0, 5.0, 1.0, 1.0]])
    assert exact_k1(m, heavy_gap) == [R(0, 1, 0, 2)]  # now covering the gap is too costly


def test_error_zero_exactly_for_rectangular_samples():
    for s in load_samples("samples/synthetic", level="mini"):
        error = evaluate(s.M, exact_k1(s.M)).total
        assert (error == 0) == (s.k_zero == 1), s.name


def test_solve_k1_uses_the_exact_solver():
    assert solve(M, 1) == exact_k1(M)


def test_solve_accepts_lists_and_booleans():
    assert solve([[True, False], [True, True]], 1) == solve([[1, 0], [1, 1]], 1)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "1"])
def test_solve_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        solve(M, k)


def test_solve_rejects_matrix_without_ones():
    with pytest.raises(ValueError, match="no 1s"):
        solve(np.zeros((3, 3)), 1)


def test_solve_k2_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        solve(M, 2)
    with pytest.raises(NotImplementedError):
        solve(M, 2, method="exact")


def test_solve_methods():
    assert solve(M, 1, method="auto") == solve(M, 1, method="exact") == exact_k1(M)


def test_solve_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        solve(M, 1, method="magic")
