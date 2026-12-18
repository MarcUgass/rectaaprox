"""Tests for the MILP method (each backend is skipped if its package is not installed)."""

import importlib.util

import numpy as np
import pytest

from rectapprox import evaluate, solve
from rectapprox.solvers.milp import ModelTooLarge, build_model, milp_result
from samplegen.reference import reference_stairs

PACKAGES = {"highs": "scipy", "cpsat": "ortools", "scip": "pyscipopt"}
BACKENDS = [pytest.param(b, marks=pytest.mark.skipif(importlib.util.find_spec(p) is None,
                                                     reason=f"{p} not installed"))
            for b, p in PACKAGES.items()]

M = reference_stairs().M


def test_model_of_the_staircase():
    model = build_model(M, 3)
    assert model.n_variables == 719          # rectangles with a positive gain
    assert model.integral
    # every rule has at least two variables, and every pair (rule, variable) is a real cover
    counts = np.bincount(model.rule, minlength=model.n_rules)
    assert counts.min() >= 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_reference_stairs(backend):
    for k, error in [(1, 6), (2, 3), (3, 2), (4, 1), (5, 0)]:
        result = milp_result(M, k, backend=backend)
        assert result.status == "optimal"
        assert result.error == error == evaluate(M, result.rects).total
        assert result.error_bound == error


@pytest.mark.parametrize("backend", BACKENDS)
def test_same_as_the_exact_solvers(backend):
    """Same error and, on ties, the same (smallest) number of rectangles."""
    rng = np.random.default_rng(3)
    for i in range(20):
        n_rows, n_cols = (int(v) for v in rng.integers(2, 7, size=2))
        m = rng.random((n_rows, n_cols)) < 0.6
        if not m.any():
            continue
        w = None if i % 2 else rng.integers(1, 4, size=m.shape).astype(float)
        for k in (1, 2, 3):
            exact = solve(m, k, w, method="guillotine")  # exact for k <= 3
            rects = solve(m, k, w, method="milp", backend=backend)
            assert evaluate(m, rects, w).total == evaluate(m, exact, w).total
            assert len(rects) == len(exact)
            assert all(not a.overlaps(b) for i, a in enumerate(rects) for b in rects[i + 1:])


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b.values[0] != "cpsat"])
def test_float_weights(backend):
    rng = np.random.default_rng(4)
    m = rng.random((5, 6)) < 0.6
    w = rng.uniform(0.5, 2.0, size=m.shape)
    rects = solve(m, 3, w, method="milp", backend=backend)
    best = evaluate(m, solve(m, 3, w, method="guillotine"), w).total
    assert evaluate(m, rects, w).total == pytest.approx(best)


def test_cpsat_needs_integer_gains():
    pytest.importorskip("ortools")
    with pytest.raises(ValueError):
        milp_result(M, 2, np.full(M.shape, 0.7) + np.eye(9) * 0.1, backend="cpsat")


def test_unknown_backend():
    with pytest.raises(ValueError):
        milp_result(M, 2, backend="nope")


@pytest.mark.parametrize("backend", BACKENDS)
def test_time_limit_gives_a_valid_bound(backend):
    """Stopped early: a valid solution, and 0 <= error_bound <= error."""
    rng = np.random.default_rng(5)
    m = rng.random((14, 14)) < 0.55
    result = milp_result(m, 6, backend=backend, time_limit=0.05, compress=False)
    assert result.status in ("optimal", "time_limit", "no_solution")
    assert result.error == evaluate(m, result.rects).total
    assert 0 <= result.error_bound <= result.error


def test_reduce_keeps_the_optimum():
    """reduce drops variables but not the optimum (nor the number of rectangles on ties)."""
    assert build_model(M, 3, reduce=True).n_variables < build_model(M, 3).n_variables
    rng = np.random.default_rng(6)
    for i in range(25):
        n_rows, n_cols = (int(v) for v in rng.integers(2, 8, size=2))
        m = rng.random((n_rows, n_cols)) < 0.6
        if not m.any():
            continue
        w = None if i % 2 else rng.uniform(0.5, 3.0, size=m.shape)
        for k in (1, 2, 3, 4):
            full = milp_result(m, k, w, compress=False)
            small = milp_result(m, k, w, compress=False, reduce=True)
            assert small.n_variables <= full.n_variables
            assert small.error == pytest.approx(full.error)
            assert len(small.rects) == len(full.rects)


def test_max_variables():
    result = milp_result(M, 3, compress=False, max_variables=100)
    assert result.status == "too_large" and result.rects == [] and result.n_variables == 719
    assert result.error == result.module_weight == 25 and result.error_bound == 0
    with pytest.raises(ModelTooLarge):
        solve(M, 3, method="milp", compress=False, max_variables=100)
    assert milp_result(M, 3, compress=False, max_variables=719).status == "optimal"
