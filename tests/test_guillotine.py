"""Tests for method="guillotine": exact solvers for k <= 3, the table over every region
for k >= 4 (``guillotine_table``, also checked against the exact solvers for k <= 3)."""

import importlib.util

import numpy as np
import pytest

from rectapprox import evaluate, solve
from rectapprox.solvers.guillotine import exact_k2, exact_k3, guillotine, guillotine_table, kadane_k1
from samplegen.io import load_samples
from samplegen.reference import reference_stairs

M = reference_stairs().M


def test_reference_stairs():
    assert [evaluate(M, guillotine(M, k)).total for k in (1, 2, 3, 4, 5)] == [6, 3, 2, 1, 0]
    assert [evaluate(M, guillotine_table(M, k)).total for k in (1, 2, 3, 4, 5)] == [6, 3, 2, 1, 0]


def test_dedicated_solvers_for_k_up_to_3():
    assert guillotine(M, 1, compress=False) == kadane_k1(M)
    assert guillotine(M, 2, compress=False) == exact_k2(M)
    assert guillotine(M, 3, compress=False) == exact_k3(M)
    for k in (1, 2, 3):
        assert solve(M, k, method="exact") == guillotine(M, k)
    with pytest.raises(NotImplementedError):
        solve(M, 4, method="exact")  # exact only where it is optimal
    with pytest.raises(ValueError, match="k1_algorithm"):
        guillotine(M, 1, k1_algorithm="fast")


def test_table_same_as_exact_for_k_up_to_3():
    """Every set of at most 3 disjoint rectangles is guillotine: same error and count."""
    rng = np.random.default_rng(2)
    matrices = [s.M for s in load_samples("samples/synthetic", level="mini")[:40]]
    matrices += [(rng.random((rng.integers(2, 8), rng.integers(2, 8))) < 0.6).astype(int)
                 for _ in range(40)]
    for m in matrices:
        if not m.any():
            continue
        for k in (1, 2, 3):
            for compress in (True, False):
                got = guillotine_table(m, k, compress=compress)
                ref = solve(m, k, method="exact")
                assert evaluate(m, got).total == evaluate(m, ref).total
                assert len(got) == len(ref)


@pytest.mark.skipif(importlib.util.find_spec("scipy") is None, reason="scipy not installed")
def test_never_better_than_the_optimum():
    from rectapprox.solvers.milp import milp_result
    rng = np.random.default_rng(4)
    for _ in range(30):
        m = (rng.random((rng.integers(2, 8), rng.integers(2, 8))) < 0.6).astype(int)
        if not m.any():
            continue
        for k in (4, 5):
            got = guillotine(m, k)
            assert len(got) <= k
            assert evaluate(m, got).total >= milp_result(m, k).error


def test_pinwheel_is_not_guillotine():
    """Four rectangles turning around an empty centre: no straight cut separates them."""
    pinwheel = [(0, 3, 0, 4), (1, 4, 4, 6), (4, 6, 3, 7), (3, 7, 1, 3)]
    m = np.zeros((7, 7), dtype=int)
    for r1, r2, c1, c2 in pinwheel:
        m[r1:r2, c1:c2] = 1
    # the pinwheel covers it with error 0, but the best guillotine solution cannot
    assert evaluate(m, guillotine(m, 4)).total > 0
    assert evaluate(m, guillotine(m, 5)).total == 0   # with one more rectangle, cuts suffice


def test_weights_and_method():
    w = np.random.default_rng(0).random(M.shape) + 0.5
    for k in (1, 2, 3):
        assert evaluate(M, guillotine_table(M, k, w, compress=False), w).total == pytest.approx(
            evaluate(M, solve(M, k, w, method="exact", compress=False), w).total)
    assert solve(M, 4, method="guillotine") == guillotine(M, 4)
