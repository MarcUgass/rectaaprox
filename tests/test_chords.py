"""Tests for method="chords": chord partition (k_zero pieces, error 0) and going down to k."""

import numpy as np
import pytest

from rectapprox import Rectangle, evaluate, k_zero, solve
from rectapprox.kzero import good_chords, non_crossing_chords
from rectapprox.solvers.chords import chord_partition, chords
from samplegen.io import load_samples
from samplegen.reference import reference_stairs

M = reference_stairs().M  # k_zero = 5


def _check_partition(m):
    rects = [Rectangle(*r) for r in chord_partition(m)]
    assert evaluate(m, rects).total == 0  # disjoint (evaluate checks) and exact
    return rects


def test_partition_has_k_zero_pieces():
    shapes = [s.M for s in load_samples("samples/synthetic", level="small")] + [M]
    for m in shapes:
        assert len(_check_partition(m)) == k_zero(m)


def test_partition_of_random_simple_shapes():
    from rectapprox import is_simple_module
    rng = np.random.default_rng(3)
    done = 0
    while done < 200:
        m = rng.random((rng.integers(2, 9), rng.integers(2, 9))) < 0.7
        if not m.any() or not is_simple_module(m):
            continue
        try:
            expected = k_zero(m)
        except ValueError:  # parts touching only at a corner
            continue
        assert len(_check_partition(m)) == expected
        done += 1


def test_partition_of_other_shapes_still_covers_exactly():
    ring = np.ones((5, 5), dtype=int)
    ring[2, 2] = 0
    two_pieces = np.zeros((4, 4), dtype=int)
    two_pieces[0, 0] = two_pieces[3, 1:] = 1
    corners = np.array([[1, 0], [0, 1]])
    for m in (ring, two_pieces, corners):
        _check_partition(m)


def test_chosen_chords_do_not_cross():
    _, horizontal, vertical = good_chords(M)
    hs, vs = non_crossing_chords(horizontal, vertical)
    for i, j1, j2 in hs:
        for j, i1, i2 in vs:
            assert not (j1 <= j <= j2 and i1 <= i <= i2)


def test_error_zero_from_k_zero_on():
    for k in (5, 6):
        rects = solve(M, k, method="chords")
        assert len(rects) == 5 and evaluate(M, rects).total == 0


def test_at_most_k_and_never_better_than_exact():
    for s in load_samples("samples/synthetic", level="mini"):
        for k in (1, 2, 3):
            rects = chords(s.M, k)
            assert len(rects) <= k
            assert evaluate(s.M, rects).total >= evaluate(s.M, solve(s.M, k, method="exact")).total


def test_merge_step_by_step():
    """4 pieces, k = 2: merge the two small ones (1 zero), then them with the middle one."""
    m = np.array([[1, 1, 1, 1, 1, 1],
                  [1, 1, 1, 1, 1, 1],
                  [1, 1, 1, 1, 0, 0],
                  [1, 1, 1, 1, 0, 0],
                  [1, 1, 0, 0, 0, 0],
                  [1, 1, 1, 0, 0, 0]])
    assert len(chord_partition(m)) == 4
    rects = chords(m, 2, compress=False)
    assert set(rects) == {Rectangle(0, 2, 0, 6), Rectangle(2, 6, 0, 4)}
    assert evaluate(m, rects).total == 3 == evaluate(m, solve(m, 2, method="exact")).total


def test_compress_and_weights():
    for k in (2, 4):
        assert evaluate(M, chords(M, k)).total == evaluate(M, chords(M, k, compress=False)).total
    w = np.random.default_rng(0).random(M.shape) + 0.5
    rects = chords(M, 3, w)
    assert len(rects) <= 3
    evaluate(M, rects, w)


def test_chain_never_worse_than_greedy():
    shapes = [s.M for s in load_samples("samples/synthetic", level="small")] + [M]
    for m in shapes:
        kz = k_zero(m)
        for k in range(1, kz + 2):
            greedy = chords(m, k, merge="greedy")
            chain = chords(m, k, merge="chain")
            assert len(chain) <= k
            e_chain = evaluate(m, chain).total  # also checks they are disjoint
            assert e_chain <= evaluate(m, greedy).total
            if k >= kz:
                assert e_chain == 0


def test_chain_on_a_staircase():
    # reference_stairs: the optimum for k = 2 is error 3; the bands of the staircase find it
    assert evaluate(M, chords(M, 2, merge="chain")).total == 3


def test_unknown_merge():
    with pytest.raises(ValueError):
        chords(M, 2, merge="nope")
