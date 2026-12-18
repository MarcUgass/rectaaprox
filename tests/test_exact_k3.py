"""Tests for the exact solver for k = 3 (two levels of guillotine cuts)."""

import itertools

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import evaluate, solve
from rectapprox.sat import SummedAreaTable
from rectapprox import k_zero
from rectapprox.solvers import exact_k2, exact_k3, kadane_k1, strips
from helpers import random_modules
from samplegen.reference import reference_stairs

M = reference_stairs().M  # optimal errors: 6 (k=1), 3 (k=2), 2 (k=3)


def total_gain(m, weights, rects) -> float:
    sat = SummedAreaTable(m, weights)
    return sum(sat.gain(r) for r in rects)


def brute_force_k3(m, weights=None) -> float:
    """Independent judge: best total gain over every set of at most 3 disjoint rectangles."""
    sat = SummedAreaTable(m, weights)
    n_rows, n_cols = m.shape
    rects = [R(r1, r2, c1, c2)
             for r1, r2 in itertools.combinations(range(n_rows + 1), 2)
             for c1, c2 in itertools.combinations(range(n_cols + 1), 2)]
    gain = {r: sat.gain(r) for r in rects}
    rects = [r for r in rects if gain[r] > 0]  # a rectangle with gain <= 0 never helps
    best = max([0.0] + [gain[r] for r in rects])
    for size in (2, 3):
        for group in itertools.combinations(rects, size):
            if not any(a.overlaps(b) for a, b in itertools.combinations(group, 2)):
                best = max(best, sum(gain[r] for r in group))
    return best


def first_cut_judge(m, weights=None) -> float:
    """Simple version of the idea: for every first cut, exact k = 2 on one side and k = 1
    on the other (sub-matrices solved again from scratch)."""
    def side(solver, rows, cols):
        sub_w = None if weights is None else weights[rows, cols]
        return total_gain(m[rows, cols], sub_w, solver(m[rows, cols], sub_w))
    best = total_gain(m, weights, exact_k2(m, weights))
    every = slice(None)
    for line in range(1, m.shape[0]):
        top, bottom = slice(0, line), slice(line, None)
        best = max(best, side(exact_k2, top, every) + side(kadane_k1, bottom, every),
                   side(kadane_k1, top, every) + side(exact_k2, bottom, every))
    for line in range(1, m.shape[1]):
        left, right = slice(0, line), slice(line, None)
        best = max(best, side(exact_k2, every, left) + side(kadane_k1, every, right),
                   side(kadane_k1, every, left) + side(exact_k2, every, right))
    return best


def random_matrices(seed, count, max_size):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        m = rng.random((rng.integers(1, max_size + 1), rng.integers(1, max_size + 1))) < 0.55
        if m.any():
            yield m, (rng.uniform(0.5, 3, m.shape) if rng.random() < 0.5 else None)


def test_reference_stairs():
    rects = exact_k3(M)
    assert evaluate(M, rects).total == 2
    assert len(rects) == 3


def test_matches_brute_force_on_small_matrices():
    for m, weights in random_matrices(seed=0, count=80, max_size=4):
        rects = exact_k3(m, weights)
        evaluate(m, rects, weights)  # raises if they overlap or do not fit
        assert len(rects) <= 3
        assert total_gain(m, weights, rects) == pytest.approx(brute_force_k3(m, weights))


def test_matches_first_cut_judge():
    for m, weights in random_matrices(seed=1, count=40, max_size=10):
        assert total_gain(m, weights, exact_k3(m, weights)) == pytest.approx(
            first_cut_judge(m, weights))


def test_samples_perfect_when_possible_and_never_worse_than_others():
    for m in random_modules(40, 8, 15, seed=1):
        error = evaluate(m, exact_k3(m)).total
        if k_zero(m) <= 3:
            assert error == 0, m.astype(int)
        assert error <= evaluate(m, exact_k2(m)).total, m.astype(int)
        assert error <= evaluate(m, strips(m, 3)).total, m.astype(int)


def test_fewer_rectangles_on_ties():
    assert exact_k3(np.ones((3, 4), dtype=int)) == [R(0, 3, 0, 4)]  # one rectangle is enough
    two = np.array([[1, 1, 0, 1, 1],
                    [1, 1, 0, 1, 1]])
    assert len(exact_k3(two)) == 2


def test_through_solve():
    assert solve(M, 3, method="guillotine") == exact_k3(M)
