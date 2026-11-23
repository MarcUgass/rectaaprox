"""Tests for samplegen.io and the reference samples."""

import json

import numpy as np

from samplegen.io import INDEX_COLUMNS, load_samples, read_index, read_sample, write_index, write_sample
from samplegen.reference import reference_stairs
from samplegen.sample import Sample
from samplegen.validate import validate_sample


def l_sample() -> Sample:
    m = np.array([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=bool)
    return Sample("L_4x5_uniform_s1", "synthetic", "L", "mini", 4, 5, "uniform", 1, 2, m)


def test_json_round_trip(tmp_path):
    original = l_sample()
    loaded = read_sample(write_sample(original, tmp_path))
    assert loaded.to_dict() == original.to_dict()


def test_json_matches_the_documented_example(tmp_path):
    data = json.loads(write_sample(l_sample(), tmp_path).read_text())
    assert list(data) == ["name", "source", "shape", "level", "N", "C",
                          "weight_mode", "seed", "k_zero", "meta", "M", "A"]
    assert data["M"][0] == [1, 1, 0, 0, 0]
    assert data["A"] is None


def test_index_matches_the_documented_example(tmp_path):
    write_sample(l_sample(), tmp_path)
    write_index(tmp_path)
    (row,) = read_index(tmp_path)
    assert list(row) == INDEX_COLUMNS
    assert row == {
        "name": "L_4x5_uniform_s1", "source": "synthetic", "shape": "L", "level": "mini",
        "N": "4", "C": "5", "weight_mode": "uniform", "seed": "1", "k_zero": "2",
        "module_weight": "14", "total_weight": "20", "file": "json/L_4x5_uniform_s1.json",
    }


def test_load_samples_with_filters(tmp_path):
    write_sample(l_sample(), tmp_path)
    write_sample(reference_stairs(), tmp_path)
    write_index(tmp_path)
    assert [s.name for s in load_samples(tmp_path, shape="L")] == ["L_4x5_uniform_s1"]
    assert len(load_samples(tmp_path)) == 2


def test_reference_stairs():
    s = reference_stairs()
    validate_sample(s)  # reference samples may have a margin of 0s
    assert (s.n_rows, s.n_cols) == (9, 9)
    assert s.module_weight == 25
    assert s.k_zero == 5
