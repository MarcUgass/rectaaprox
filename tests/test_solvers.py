"""Tests for the solvers and the solve() entry point."""

import itertools

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import evaluate, solve
from rectapprox.solvers import exact_k1, kadane_k1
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
    assert solve(M, 1) == kadane_k1(M)  # default for k = 1: Kadane


def test_solve_accepts_lists_and_booleans():
    assert solve([[True, False], [True, True]], 1) == solve([[1, 0], [1, 1]], 1)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "1"])
def test_solve_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        solve(M, k)


def test_solve_rejects_matrix_without_ones():
    with pytest.raises(ValueError, match="no 1s"):
        solve(np.zeros((3, 3)), 1)


def test_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        solve(M, 4, method="exact")  # exact only up to k = 3


def test_solve_methods():
    assert solve(M, 1, method="exact") == kadane_k1(M)
    for k in (1, 2, 3, 4):  # "auto" = strips for every k
        assert solve(M, k) == solve(M, k, method="auto") == solve(M, k, method="strips")


def test_solve_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        solve(M, 1, method="magic")


# --- Kadane (2D maximum subarray) for k = 1 ----------------------------------------------

def test_kadane_matches_brute_force():
    """Same gain as the brute force (the rectangle may differ on ties)."""
    from rectapprox.solvers import kadane_k1
    rng = np.random.default_rng(1)
    for _ in range(300):
        m = rng.random((rng.integers(1, 9), rng.integers(1, 9))) < 0.55
        if not m.any():
            continue
        weights = rng.uniform(0.5, 3, m.shape) if rng.random() < 0.5 else None
        brute, kadane = exact_k1(m, weights), kadane_k1(m, weights)
        assert len(brute) == len(kadane)
        assert evaluate(m, kadane, weights).total == pytest.approx(evaluate(m, brute, weights).total)


def test_kadane_on_reference_and_samples():
    from rectapprox.solvers import kadane_k1
    from samplegen.io import load_samples
    assert evaluate(M, kadane_k1(M)).total == 6
    for s in load_samples("samples/synthetic", level="small"):
        assert evaluate(s.M, kadane_k1(s.M)).total == evaluate(s.M, exact_k1(s.M)).total, s.name


def test_kadane_through_solve():
    from rectapprox.solvers import kadane_k1
    assert solve(M, 1, method="exact", k1_algorithm="kadane") == kadane_k1(M)
    assert solve(M, 1, method="exact", k1_algorithm="brute") == exact_k1(M)
    with pytest.raises(ValueError):
        solve(M, 1, method="exact", k1_algorithm="fast")


def test_exact_k3_through_solve():
    from rectapprox.solvers import exact_k3
    assert solve(M, 3, method="exact") == exact_k3(M)


# --- k chosen from the shape (k=None) ------------------------------------------------

L_SHAPE = np.zeros((6, 6), dtype=int)
L_SHAPE[1:5, 1:3] = 1
L_SHAPE[3:5, 1:5] = 1  # an L: 2 rectangles give error 0


def test_choose_k_is_k_zero_up_to_max_k():
    from rectapprox import choose_k, k_zero
    assert k_zero(L_SHAPE) == 2 and choose_k(L_SHAPE) == 2
    assert k_zero(M) == 5 and choose_k(M) == 4  # the staircase needs 5: capped at 4
    assert choose_k(M, max_k=3) == 3 and choose_k(M, max_k=6) == 5


def test_choose_k_uses_max_k_when_k_zero_is_not_defined():
    from rectapprox import choose_k
    ring = np.ones((5, 5), dtype=int)
    ring[2, 2] = 0  # a hole
    two_pieces = np.zeros((5, 5), dtype=int)
    two_pieces[0, 0] = two_pieces[4, 4] = 1
    corners = np.array([[1, 0], [0, 1]])  # pieces touching only at a corner
    for m in (ring, two_pieces, corners):
        assert choose_k(m) == 4 and choose_k(m, max_k=2) == 2


def test_solve_without_k():
    rects = solve(L_SHAPE)
    assert len(rects) == 2 and evaluate(L_SHAPE, rects).total == 0
    assert solve(L_SHAPE) == solve(L_SHAPE, 2)
    assert solve(M) == solve(M, 4)  # k_zero = 5 > max_k
    assert solve(M, max_k=2) == solve(M, 2)
    assert solve(M, 1, max_k=3) == solve(M, 1)  # max_k is ignored when k is given
    assert solve(np.ones((3, 4))) == [R(0, 3, 0, 4)]


@pytest.mark.parametrize("max_k", [0, -1, 2.5, True])
def test_solve_rejects_bad_max_k(max_k):
    with pytest.raises(ValueError, match="max_k"):
        solve(M, max_k=max_k)
