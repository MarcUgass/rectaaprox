"""Tests for rectapprox.evaluate (error of a solution)."""

import numpy as np
import pytest

from rectapprox import Rectangle as R
from rectapprox import evaluate
from samplegen.reference import reference_stairs

M = reference_stairs().M  # 9x9 staircase, 25 ones, margin of 0s


@pytest.mark.parametrize(
    "rects, total, excess, defect",
    [
        # Hand-checked solutions of the reference staircase
        ([R(1, 7, 1, 5)], 7, 3, 4),
        ([R(1, 7, 1, 6)], 7, 6, 1),
        ([R(1, 7, 1, 4), R(1, 5, 4, 6)], 3, 2, 1),
        ([R(1, 4, 1, 6), R(4, 7, 1, 4)], 3, 1, 2),
        # Optimal solutions for k = 1, 2, 3 (found by exhaustive search)
        ([R(1, 6, 1, 6)], 6, 3, 3),
        ([R(1, 5, 1, 6), R(5, 8, 1, 3)], 3, None, None),
        ([R(1, 5, 1, 6), R(5, 7, 1, 3), R(7, 8, 1, 2)], 2, None, None),
    ],
)
def test_reference_stairs(rects, total, excess, defect):
    report = evaluate(M, rects)
    assert report.total == total
    assert report.excess + report.defect == report.total
    if excess is not None:
        assert (report.excess, report.defect) == (excess, defect)
    assert report.module_weight == 25
    assert report.relative == pytest.approx(total / 25)


def test_no_rectangles_leaves_every_one_out():
    report = evaluate(M, [])
    assert (report.total, report.excess, report.defect) == (25, 0, 25)
    assert report.relative == 1.0


def test_covering_the_whole_matrix_covers_every_zero():
    report = evaluate(M, [R(0, 9, 0, 9)])
    assert (report.excess, report.defect) == (81 - 25, 0)


def test_exact_cover_has_no_error():
    l_shape = np.array([[1, 0], [1, 1]])
    report = evaluate(l_shape, [R(0, 2, 0, 1), R(1, 2, 1, 2)])
    assert report.total == 0 and report.relative == 0.0


def test_weights_are_summed_instead_of_counting_cells():
    m = np.array([[1, 0]])
    weights = np.array([[2.0, 5.0]])
    assert evaluate(m, [R(0, 1, 0, 2)], weights).excess == 5
    report = evaluate(m, [], weights)
    assert report.defect == 2 and report.module_weight == 2


def test_overlapping_rectangles_raise():
    with pytest.raises(ValueError, match="overlap"):
        evaluate(M, [R(1, 5, 1, 5), R(3, 7, 3, 7)])


def test_rectangle_outside_the_matrix_raises():
    with pytest.raises(ValueError, match="does not fit"):
        evaluate(M, [R(5, 10, 0, 3)])


def test_wrong_weights_raise():
    with pytest.raises(ValueError, match="shape"):
        evaluate(M, [], np.ones((3, 3)))
    with pytest.raises(ValueError, match="> 0"):
        evaluate(M, [], np.zeros(M.shape))


def test_matrix_without_ones_raises():
    with pytest.raises(ValueError, match="no 1s"):
        evaluate(np.zeros((3, 3)), [])


def test_non_rectangle_raises():
    with pytest.raises(TypeError):
        evaluate(M, [(1, 5, 1, 5)])
