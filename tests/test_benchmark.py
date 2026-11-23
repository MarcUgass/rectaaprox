"""Quick end-to-end test of experiments/benchmark.py on a few samples."""

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from rectapprox import Rectangle
from samplegen.generate import generate_all

SCRIPT = Path(__file__).parent.parent / "experiments" / "benchmark.py"


def load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rectangles_round_trip_as_text():
    bench = load_benchmark()
    rects = [Rectangle(1, 6, 1, 6), Rectangle(5, 8, 1, 3)]
    assert bench.decode_rects(bench.encode_rects(rects)) == rects
    assert bench.decode_rects("") == []


def test_best_skips_perfect_solutions():
    bench = load_benchmark()
    rows = [{"total": 0, "relative": 0.0}, {"total": 3, "relative": 0.2}, {"total": 1, "relative": 0.1}]
    assert [r["total"] for r in bench._best(rows, 5)] == [1, 3]
    assert [r["total"] for r in bench._worst(rows, 2)] == [3, 1]


def test_groups():
    bench = load_benchmark()
    assert bench.group_of("synthetic", "free3") == "random"
    assert bench.group_of("synthetic", "kzero12") == "random"
    assert bench.group_of("synthetic", "cutnotch2") == "realistic"
    assert bench.group_of("synthetic", "stairs4") == "families"
    assert bench.group_of("synthetic", "L") == "families"
    assert bench.group_of("reference", "reference") == "reference"
    assert bench.group_of("floorset", "block") == "floorset"


def test_spearman():
    bench = load_benchmark()
    assert bench.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert bench.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert bench.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)  # ties
    assert bench.spearman([1, 1, 1], [1, 2, 3]) != bench.spearman([1, 1, 1], [1, 2, 3])  # NaN


def test_run_and_show(tmp_path):
    pytest.importorskip("matplotlib")
    samples = tmp_path / "samples"
    generate_all(samples, copies=1, levels=["mini"])
    out = tmp_path / "run"
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--samples", str(samples),
         "--k", "1", "2", "--out", str(out), "--images", "4"],
        capture_output=True, text=True, check=True,
    )
    assert "method=auto · k=1" in done.stdout
    assert "group × size level" in done.stdout
    assert "Spearman k_zero–error" in done.stdout
    assert "not implemented (skipped): auto k=2" in done.stdout
    assert "FAIL" not in done.stdout

    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    solved = [r for r in rows if r["status"] == "ok"]
    assert len(solved) == len(rows) / 2  # k=2 is not implemented yet
    assert all(r["ok"] == "True" for r in solved)
    assert (out / "summary.txt").exists()
    for name in ("worst", "best", "random"):
        assert (out / "png" / "all" / f"{name}_auto_k1.png").exists()
    for group in ("random", "families", "realistic"):
        assert (out / "png" / group / "worst_auto_k1.png").exists()
        assert (out / "png" / group / "best_auto_k1.png").exists()

    shown = subprocess.run([sys.executable, str(SCRIPT), "show", str(out)],
                           capture_output=True, text=True, check=True)
    assert "method=auto · k=1" in shown.stdout


def test_groups_filter(tmp_path):
    samples = tmp_path / "samples"
    generate_all(samples, copies=1, levels=["mini"])
    out = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--samples", str(samples), "--k", "1",
         "--groups", "realistic", "--out", str(out), "--images", "0"],
        capture_output=True, text=True, check=True,
    )
    with (out / "results.csv").open() as f:
        groups = {r["group"] for r in csv.DictReader(f)}
    assert groups == {"realistic"}
