"""Tests for rectapprox.Rectangle."""

import numpy as np
import pytest

from rectapprox import Rectangle


def test_size_properties():
    r = Rectangle(1, 4, 2, 7)  # rows 1..3, columns 2..6
    assert (r.height, r.width, r.n_cells) == (3, 5, 15)


def test_slices_cut_the_matrix():
    m = np.arange(30).reshape(5, 6)
    r = Rectangle(1, 3, 2, 4)
    assert np.array_equal(m[r.slices], m[1:3, 2:4])


@pytest.mark.parametrize(
    "bounds",
    [(2, 2, 0, 1), (3, 1, 0, 1), (0, 1, 4, 4), (-1, 2, 0, 1)],
)
def test_invalid_bounds_raise(bounds):
    with pytest.raises(ValueError):
        Rectangle(*bounds)


def test_non_integer_bounds_raise():
    with pytest.raises(TypeError):
        Rectangle(0, 1.5, 0, 1)


def test_numpy_integers_are_accepted():
    r = Rectangle(np.int64(0), np.int64(2), 0, 3)
    assert r.n_cells == 6


def test_is_hashable_and_immutable():
    r = Rectangle(0, 2, 0, 2)
    assert {r, Rectangle(0, 2, 0, 2)} == {r}
    with pytest.raises(AttributeError):
        r.r1 = 1


A = Rectangle(0, 2, 0, 2)  # 2x2 block in the top-left corner


@pytest.mark.parametrize(
    "other, overlaps, touches",
    [
        (Rectangle(1, 3, 1, 3), True, False),   # shares cell (1, 1)
        (Rectangle(0, 2, 2, 4), False, True),   # right neighbour, full side
        (Rectangle(1, 4, 2, 3), False, True),   # right neighbour, partial side
        (Rectangle(2, 3, 0, 1), False, True),   # below, partial side
        (Rectangle(2, 4, 2, 4), False, False),  # only a corner in common
        (Rectangle(0, 2, 3, 5), False, False),  # gap of one column
        (Rectangle(0, 2, 0, 2), True, False),   # identical
    ],
)
def test_overlaps_and_touches(other, overlaps, touches):
    assert A.overlaps(other) is overlaps
    assert other.overlaps(A) is overlaps
    assert A.touches(other) is touches
    assert other.touches(A) is touches


def test_paint_sets_values_in_place():
    m = np.zeros((3, 4), dtype=int)
    Rectangle(0, 2, 1, 3).paint(m)
    assert m.tolist() == [[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
    Rectangle(0, 1, 1, 2).paint(m, value=0)
    assert m[0, 1] == 0


def test_paint_outside_matrix_raises():
    m = np.zeros((3, 3), dtype=int)
    with pytest.raises(ValueError):
        Rectangle(1, 4, 0, 1).paint(m)


def test_transposed():
    import numpy as np
    r = Rectangle(1, 3, 0, 5)
    assert r.transposed() == Rectangle(0, 5, 1, 3)
    assert r.transposed().transposed() == r
    m = np.arange(30).reshape(5, 6)
    assert (m[r.slices].T == m.T[r.transposed().slices]).all()
