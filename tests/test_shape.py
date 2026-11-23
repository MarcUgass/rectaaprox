"""Tests for rectapprox.shape (connectivity, holes, borders, bounding box)."""

import numpy as np
import pytest

from rectapprox import (
    Rectangle,
    bounding_box,
    has_holes,
    is_connected,
    is_simple_module,
    touches_all_borders,
)


def grid(*rows: str) -> np.ndarray:
    return np.array([[ch == "#" for ch in row] for row in rows])


def test_connected_l_shape():
    assert is_connected(grid("#.", "##"))


def test_two_pieces_are_not_connected():
    assert not is_connected(grid("#..", "...", "..#"))


def test_corner_contact_is_not_connected():
    assert not is_connected(grid("#.", ".#"))


def test_empty_matrix_is_not_connected():
    assert not is_connected(np.zeros((2, 2), dtype=bool))


def test_ring_has_a_hole():
    assert has_holes(grid("###", "#.#", "###"))


def test_notch_open_to_the_border_is_not_a_hole():
    assert not has_holes(grid("#.#", "#.#", "###"))


def test_zero_closed_by_a_corner_contact_is_a_hole():
    # the 0 in the middle can only escape diagonally
    assert has_holes(grid(".#.", "#.#", ".##"))


def test_touches_all_borders():
    assert touches_all_borders(grid("#..", "#..", "###"))
    assert not touches_all_borders(grid("....", ".##.", ".##.", "...."))


def test_is_simple_module():
    assert is_simple_module(grid("##", "#."))
    assert not is_simple_module(grid("###", "#.#", "###"))


def test_bounding_box_crops_the_margin():
    m = grid("....", ".##.", ".#..", "....")
    box = bounding_box(m)
    assert box == Rectangle(1, 3, 1, 3)
    assert m[box.slices].tolist() == [[True, True], [True, False]]


def test_bounding_box_of_empty_matrix_raises():
    with pytest.raises(ValueError):
        bounding_box(np.zeros((3, 3), dtype=bool))


def test_non_2d_input_raises():
    with pytest.raises(ValueError):
        is_connected([1, 0, 1])
