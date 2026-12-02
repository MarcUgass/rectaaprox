"""Tests for the heuristic solvers: greedy (peeling) and beam search."""

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import evaluate, solve
from rectapprox.solvers import beam_search, exact_k1, exact_k2, greedy_peel
from samplegen.io import load_samples
from samplegen.reference import reference_stairs

M = reference_stairs().M  # optimal errors: 6 (k=1), 3 (k=2), 2 (k=3)

HEURISTICS = {
    "greedy": lambda m, k: greedy_peel(m, k),
    "beam": lambda m, k: beam_search(m, k),  # defaults: bands + optimistic
    "beam-gain": lambda m, k: beam_search(m, k, score="gain"),
}


@pytest.mark.parametrize("method, expected", [
    ("greedy", [6, 4, 3]),
    ("beam", [6, 3, 2]),
    ("beam-gain", [6, 3, 2]),
])
def test_reference_stairs(method, expected):
    assert [evaluate(M, HEURISTICS[method](M, k)).total for k in (1, 2, 3)] == expected


@pytest.mark.parametrize("method", HEURISTICS)
def test_valid_and_never_better_than_exact(method):
    """Solutions are disjoint (evaluate checks it), k=1 is exact, never beat the optimum,
    and more rectangles never make the error worse."""
    for s in load_samples("samples/synthetic", level="mini"):
        errors = [evaluate(s.M, HEURISTICS[method](s.M, k)).total for k in (1, 2, 3)]
        assert errors[0] == evaluate(s.M, exact_k1(s.M)).total, s.name
        assert errors[1] >= evaluate(s.M, exact_k2(s.M)).total, s.name
        assert errors[0] >= errors[1] >= errors[2], s.name
        if s.k_zero == 1:
            assert errors[0] == 0


def test_greedy_commits_to_the_first_rectangle():
    m = np.array([[1, 1, 0, 1, 1],
                  [1, 1, 0, 1, 1]])
    assert greedy_peel(m, 2) == [R(0, 2, 0, 5)]  # the best single rectangle covers the gap...
    assert evaluate(m, exact_k2(m)).total == 0   # ...although two rectangles would be perfect


def test_beam_width_one_is_greedy_on_its_candidates():
    rects = beam_search(M, 3, beam_width=1, score="gain")
    assert len(rects) <= 3
    assert evaluate(M, rects).total >= 2


def test_band_candidates_contain_the_optimal_pieces():
    from rectapprox.sat import SummedAreaTable
    from rectapprox.solvers.beam.search import band_candidates
    pool, _ = band_candidates(SummedAreaTable(M))
    pool = {tuple(b) for b in pool}
    assert (1, 5, 1, 6) in pool and (5, 8, 1, 3) in pool  # the two pieces of the k=2 optimum


def test_solve_methods_and_options():
    assert solve(M, 2, method="greedy") == greedy_peel(M, 2)
    assert solve(M, 3, method="beam", beam_width=5) == beam_search(M, 3, beam_width=5)
    with pytest.raises(ValueError):
        solve(M, 2, method="beam", score="unknown")
    with pytest.raises(TypeError):
        solve(M, 2, method="exact", beam_width=5)


def _z_shape():
    """A Z made of two bars (one of the shapes where the plain beam pruned a needed piece)."""
    m = np.zeros((10, 13), dtype=int)
    m[0:4, 4:13] = 1   # top bar
    m[4:10, 0:11] = 1  # bottom bar
    return m


def test_optimistic_score_keeps_the_piece_the_plain_beam_prunes():
    m = _z_shape()
    # the 10 best candidates are near-copies of the big rectangle covering both bars,
    # so ranking by the current gain prunes the bottom bar at step 1
    assert evaluate(m, beam_search(m, 2, score="gain", compress=False)).total > 0
    # (on the compressed matrix, 2 x 3, there are no near-copies and it finds the pair)
    assert evaluate(m, beam_search(m, 2, score="gain")).total == 0
    # adding the best candidate it can still take, {bottom bar} is worth 66 + 36: kept
    assert evaluate(m, beam_search(m, 2, score="optimistic")).total == 0
    assert beam_search(m, 2) == beam_search(m, 2, score="optimistic")  # the default


def test_optimistic_score_matches_exact_for_k2():
    rng = np.random.default_rng(0)
    for _ in range(40):
        m = rng.random((rng.integers(2, 8), rng.integers(2, 8))) < 0.6
        if not m.any():
            continue
        best = evaluate(m, exact_k2(m)).total
        assert evaluate(m, beam_search(m, 2, score="optimistic")).total == best


def test_unknown_score():
    with pytest.raises(ValueError):
        beam_search(M, 2, score="unknown")
