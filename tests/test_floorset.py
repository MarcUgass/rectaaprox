"""Tests for samplegen.sources.floorset (polygon -> matrix conversion)."""

from pathlib import Path

import numpy as np
import pytest

from samplegen.sources.floorset import block_samples, rasterize
from samplegen.validate import problems

# 8 x 6 floorplan (x to the right, y up) tiled by an L and a rectangle:
#   y=6 +-----+---+
#       |  L  | R |   R = [6,8] x [2,6]
#   y=2 |     +---+
#       |         |
#   y=0 +---------+
L_SHAPE = np.array([[0, 0], [0, 6], [6, 6], [6, 2], [8, 2], [8, 0]])
RECT = np.array([[6, 2], [6, 6], [8, 6], [8, 2]])


def test_rasterize_exact():
    labels = rasterize([L_SHAPE, RECT], pixel=1)
    assert labels.shape == (6, 8)
    assert (labels >= 0).all()  # the tiling covers every pixel
    assert (labels[:4, 6:] == 1).all()  # rectangle: top 4 rows (y up -> row 0 at top)
    assert (labels[4:, :] == 0).all() and (labels[:, :6] == 0).all()


def test_rasterize_coarse_pixels():
    labels = rasterize([L_SHAPE, RECT], pixel=2)
    assert labels.shape == (3, 4)
    assert labels.tolist() == [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0]]


def test_block_samples_keep_neighbours_as_zero():
    big_l = L_SHAPE * 2  # 16 x 12, so both windows are at least 4 cells
    big_r = RECT * 2
    samples, skipped = block_samples("test", [big_l, big_r], pixel=1)
    assert not skipped
    l_sample, r_sample = samples
    assert (l_sample.n_rows, l_sample.n_cols) == (12, 16)
    assert l_sample.k_zero == 2 and r_sample.k_zero == 1
    assert not l_sample.M[:8, 12:].any()  # where the rectangle is: 0
    assert l_sample.meta["polygon"] == big_l.tolist()
    for s in samples:
        assert problems(s) == []


def test_small_blocks_are_skipped():
    samples, skipped = block_samples("test", [L_SHAPE, RECT], pixel=1)
    assert [s.meta["block"] for s in samples] == [0]  # the 2-wide rectangle is too thin
    assert sum(skipped.values()) == 1


RAW = Path("data/raw/floorset/PrimeTensorDataTest")


@pytest.mark.skipif(not RAW.exists(), reason="FloorSet test data not downloaded")
def test_read_real_floorplans():
    pytest.importorskip("torch")
    from samplegen.sources.floorset import read_floorplans

    floorplan_id, polygons = next(iter(read_floorplans(RAW)))
    assert floorplan_id == "n21_f1_l0"
    assert len(polygons) == 21
    labels = rasterize(polygons)
    assert (labels >= 0).all()  # FloorSet floorplans cover the whole chip
