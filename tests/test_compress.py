"""Tests for the preprocessing that merges identical consecutive rows and columns."""

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import evaluate, solve
from rectapprox.compress import compress
from samplegen.io import load_samples
from samplegen.reference import reference_stairs

M = reference_stairs().M  # rows 1-3 are identical


def with_repeats(rng, max_size=6, max_repeat=3):
    """A random matrix whose rows and columns are repeated a random number of times."""
    base = rng.random((rng.integers(1, max_size + 1), rng.integers(1, max_size + 1))) < 0.55
    rows = rng.integers(1, max_repeat + 1, base.shape[0])
    cols = rng.integers(1, max_repeat + 1, base.shape[1])
    return np.repeat(np.repeat(base, rows, axis=0), cols, axis=1)


def test_merges_identical_rows_and_columns():
    m = np.array([[0, 0, 1, 1, 1],
                  [0, 0, 1, 1, 1],
                  [1, 1, 1, 1, 1],
                  [1, 1, 1, 0, 0]])
    c = compress(m)
    assert c.matrix.astype(int).tolist() == [[0, 1, 1], [1, 1, 1], [1, 1, 0]]
    assert c.row_lines.tolist() == [0, 2, 3, 4]
    assert c.col_lines.tolist() == [0, 2, 3, 5]
    assert c.weights.tolist() == [[4, 2, 4], [2, 1, 2], [2, 1, 2]]  # cells each one stands for
    assert c.merged
    assert c.expand([R(0, 2, 1, 3)]) == [R(0, 3, 2, 5)]  # back to the original lines


def test_same_error_in_both_matrices():
    """A solution of the compressed matrix, expanded, has the same error in the original."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = with_repeats(rng)
        if not m.any():
            continue
        c = compress(m)
        rects = solve(c.matrix, 2, c.weights, method="exact")
        assert evaluate(m, c.expand(rects)).total == pytest.approx(
            evaluate(c.matrix, rects, c.weights).total)


def test_uniform_weights_are_compressed_and_scaled():
    c = compress(M, np.full(M.shape, 2.0))
    assert c.merged
    assert c.weights.sum() == pytest.approx(2.0 * M.size)


def test_different_weights_leave_the_matrix_as_it_is():
    weights = np.ones(M.shape)
    weights[0, 0] = 3.0
    c = compress(M, weights)
    assert not c.merged
    assert (c.matrix == M.astype(bool)).all() and (c.weights == weights).all()


@pytest.mark.parametrize("k", [1, 2, 3])
def test_exact_with_compression_reaches_the_same_optimum(k):
    rng = np.random.default_rng(k)
    matrices = [M] + [with_repeats(rng) for _ in range(40)]
    matrices += [s.M for s in load_samples("samples/synthetic", level="small")]
    for m in matrices:
        if not m.any():
            continue
        plain = evaluate(m, solve(m, k, method="exact", compress=False)).total
        rects = solve(m, k, method="exact", compress=True)
        assert len(rects) <= k
        assert evaluate(m, rects).total == pytest.approx(plain)  # evaluate also checks overlaps


@pytest.mark.parametrize("method", ["greedy", "beam"])
def test_heuristics_with_compression_give_valid_solutions(method):
    """Heuristics on the compressed matrix: valid (disjoint) and never better than exact."""
    rng = np.random.default_rng(7)
    for m in [M] + [with_repeats(rng) for _ in range(30)]:
        if not m.any():
            continue
        for k in (1, 2, 3):
            rects = solve(m, k, method=method, compress=True)
            assert len(rects) <= k
            assert evaluate(m, rects).total >= evaluate(m, solve(m, k, method="exact")).total - 1e-9


def test_solve_compressed_is_what_the_option_does():
    from rectapprox.compress import solve_compressed
    from rectapprox.solvers import beam_search, greedy_peel
    assert solve(M, 3, method="greedy", compress=True) == solve_compressed(greedy_peel, M, 3)
    assert solve(M, 3, method="beam", compress=True) == solve_compressed(beam_search, M, 3)
