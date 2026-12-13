"""Tests for samplegen.shapes: rules, realism limits and k_zero of every builder."""

import numpy as np
import pytest

from samplegen.config import MIN_FILL
from rectapprox.kzero import k_zero
from samplegen.shapes import (
    FAMILIES, expected_k_zero, fill, fits, is_valid_shape, make_cut, make_free, make_kzero,
    make_named, min_thickness, parse_shape, realism_problems, thin_cells,
)

SEEDS = range(30)


@pytest.mark.parametrize("shape", list(FAMILIES) + ["stairs3", "stairs5"])
def test_named_shapes_are_valid_and_thick(shape):
    built = 0
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        n_rows, n_cols = (int(v) for v in rng.integers(8, 16, size=2))
        if not fits(shape, n_rows, n_cols):
            continue
        m = make_named(shape, n_rows, n_cols, rng)
        built += 1
        assert m.shape == (n_rows, n_cols)
        assert is_valid_shape(m)
        assert k_zero(m) == expected_k_zero(shape)
        assert realism_problems(shape, m) == []
    assert built > 0


def test_minimum_thickness_changes_what_fits():
    assert min_thickness(7) == 2 and min_thickness(50) == 5
    assert not fits("E", 7, 7)  # 5 pieces of >= 2 rows need 10 rows
    assert fits("E", 10, 4) and fits("E", 4, 10)
    assert fits("H", 6, 6) and not fits("H", 5, 6)


def test_thin_cells():
    m = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=bool)
    assert thin_cells(m).sum() == 2  # the 1-cell wide arm at the bottom-left


@pytest.mark.parametrize("notches", [1, 2, 4])
def test_free_shapes_are_valid_thick_and_full_enough(notches):
    for seed in SEEDS:
        m = make_free(12, 14, notches, np.random.default_rng(seed))
        assert m.shape == (12, 14)
        assert is_valid_shape(m) and not m.all()
        assert realism_problems(f"free{notches}", m) == []


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_kzero_shapes_need_exactly_k(k):
    for seed in range(10):
        m = make_kzero(k, 8, 15, np.random.default_rng(seed))
        assert all(8 <= n <= 15 for n in m.shape)
        assert is_valid_shape(m)
        assert k_zero(m) == k
        assert realism_problems(f"kzero{k}", m) == []


@pytest.mark.parametrize("corners", [1, 2, 3, 4])
@pytest.mark.parametrize("notch", [False, True])
def test_cut_shapes_are_valid_and_full_enough(corners, notch):
    for seed in SEEDS:
        m = make_cut(12, 14, corners, np.random.default_rng(seed), notch=notch)
        assert m.shape == (12, 14)
        assert is_valid_shape(m)
        assert fill(m) >= MIN_FILL
        assert k_zero(m) >= 2  # at least one corner was cut


def test_cut_diagonals_have_different_slopes():
    """Single-corner cuts must not all have the same staircase."""
    shapes = {make_cut(15, 15, 1, np.random.default_rng(s)).tobytes() for s in range(20)}
    assert len(shapes) > 15


def test_cut_can_have_long_diagonals():
    """Some single cuts must take most of both sides (long diagonal staircases)."""
    removed = [1 - fill(make_cut(9, 9, 1, np.random.default_rng(s))) for s in range(200)]
    assert max(removed) > 0.3


def test_same_seed_same_shape():
    a = make_cut(10, 10, 2, np.random.default_rng(7), notch=True)
    b = make_cut(10, 10, 2, np.random.default_rng(7), notch=True)
    assert np.array_equal(a, b)


def test_parse_shape():
    assert parse_shape("L") == ("L", None)
    assert parse_shape("stairs4") == ("stairs", 4)
    assert parse_shape("cut3") == ("cut", 3)
    assert parse_shape("cutnotch2") == ("cutnotch", 2)
    with pytest.raises(ValueError):
        parse_shape("circle")
