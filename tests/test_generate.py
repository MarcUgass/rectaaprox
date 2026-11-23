"""Tests for samplegen.generate: combinations, reproducibility and the full pipeline."""

import numpy as np
import pytest

from samplegen.config import STAIRCASE_COPIES_FACTOR
from samplegen.generate import SampleSpec, all_specs, build_sample, generate_all, shapes_for_level
from samplegen.io import read_index, read_sample
from samplegen.validate import problems


def test_bigger_levels_have_more_shapes():
    counts = [len(shapes_for_level(level)) for level in ("mini", "small", "medium", "large")]
    assert counts == sorted(counts) and counts[0] < counts[-1]


def test_mini_shapes():
    # E does not fit: its 5 row pieces of >= 2 cells need 10 rows (mini goes up to 7)
    assert shapes_for_level("mini") == [
        "rect", "L", "T", "Z", "U", "H", "cross",
        "stairs3", "stairs4", "free1", "free2", "kzero1", "kzero2", "kzero3", "kzero4",
        "cut1", "cut2", "cut3", "cut4", "cutnotch1", "cutnotch2", "cutnotch3", "cutnotch4",
    ]


def test_staircase_shapes_get_more_copies():
    specs = all_specs(copies=3, levels=["mini"])
    per_shape = {}
    for s in specs:
        per_shape[s.shape] = per_shape.get(s.shape, 0) + 1
    assert per_shape["L"] == 3
    assert per_shape["cut2"] == per_shape["cutnotch4"] == 3 * STAIRCASE_COPIES_FACTOR
    # 15 shapes x 3 copies + 8 staircase shapes x 9 copies
    assert len(specs) == 15 * 3 + 8 * 3 * STAIRCASE_COPIES_FACTOR


def test_same_spec_same_sample():
    spec = SampleSpec("cutnotch2", "small", "uniform", 1)
    a, b = build_sample(spec), build_sample(spec)
    assert a.name == b.name and np.array_equal(a.M, b.M)


def test_different_seeds_give_different_samples():
    a = build_sample(SampleSpec("cut1", "small", "uniform", 1))
    b = build_sample(SampleSpec("cut1", "small", "uniform", 2))
    assert a.name != b.name or not np.array_equal(a.M, b.M)


@pytest.mark.parametrize("level", ["mini", "small"])
def test_generate_all_writes_valid_samples(tmp_path, level):
    samples = generate_all(tmp_path, copies=1, levels=[level])
    rows = read_index(tmp_path)
    assert len(rows) == len(samples) == len(all_specs(1, [level])) + 1  # + reference_stairs
    assert len({row["name"] for row in rows}) == len(rows)  # unique names
    for row in rows:
        assert problems(read_sample(tmp_path / row["file"])) == []


def test_clean_removes_old_files(tmp_path):
    generate_all(tmp_path, copies=2, levels=["mini"])
    generate_all(tmp_path, copies=1, levels=["mini"], clean=True)
    assert len(read_index(tmp_path)) == len(all_specs(1, ["mini"])) + 1
