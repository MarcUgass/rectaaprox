"""Tests for method="chords": chord partition (k_zero pieces, error 0) and going down to k."""

import numpy as np

from rectapprox import Rectangle, evaluate, k_zero, solve
from rectapprox.kzero import good_chords, non_crossing_chords
from rectapprox.solvers.chords import chord_partition, chords
from helpers import random_modules
from samplegen.reference import reference_stairs

M = reference_stairs().M  # k_zero = 5


def _check_partition(m):
    rects = [Rectangle(*r) for r in chord_partition(m)]
    assert evaluate(m, rects).total == 0  # disjoint (evaluate checks) and exact
    return rects


def test_partition_has_k_zero_pieces():
    for m in random_modules(40, 8, 15, seed=1) + [M]:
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
    for m in random_modules(60):
        for k in (1, 2, 3):
            rects = chords(m, k)
            assert len(rects) <= k
            assert evaluate(m, rects).total >= evaluate(m, solve(m, k, method="guillotine")).total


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
    assert evaluate(m, rects).total == 3 == evaluate(m, solve(m, 2, method="guillotine")).total


def test_compress_and_weights():
    for k in (2, 4):
        assert evaluate(M, chords(M, k)).total == evaluate(M, chords(M, k, compress=False)).total
    w = np.random.default_rng(0).random(M.shape) + 0.5
    rects = chords(M, 3, w)
    assert len(rects) <= 3
    evaluate(M, rects, w)


def test_error_zero_from_k_zero_on_random_modules():
    for m in random_modules(40, 8, 15, seed=2):
        kz = k_zero(m)
        for k in (kz, kz + 1):
            rects = chords(m, k)
            assert len(rects) == kz and evaluate(m, rects).total == 0
