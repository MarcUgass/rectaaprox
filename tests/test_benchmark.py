"""Quick end-to-end test of experiments/benchmark.py on a few samples."""

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import random_modules
from rectapprox import Rectangle, k_zero
from samplegen.io import write_index, write_sample
from samplegen.reference import reference_stairs
from samplegen.sample import SYNTHETIC, Sample

SCRIPT = Path(__file__).parent.parent / "experiments" / "benchmark.py"


def write_samples(folder: Path, count: int = 12) -> Path:
    """A small sample folder (random modules + the reference) in the common format."""
    for i, m in enumerate(random_modules(count)):
        write_sample(Sample(name=f"module{i}", source=SYNTHETIC, shape="random", level="mini",
                            n_rows=m.shape[0], n_cols=m.shape[1], weight_mode="uniform", seed=i,
                            k_zero=k_zero(m), M=m), folder)
    write_sample(reference_stairs(), folder)
    write_index(folder)
    return folder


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


def test_parse_spec():
    bench = load_benchmark()
    assert bench.parse_spec("milp") == ("milp", {})
    assert bench.parse_spec("milp:backend=scip,time_limit=1,max_variables=None") == (
        "milp", {"backend": "scip", "time_limit": 1, "max_variables": None})
    assert bench.safe_name("milp-highs:time_limit=1") == "milp-highs-time_limit-1"


def test_is_exact():
    bench = load_benchmark()
    assert not bench.is_exact("strips", 2) and not bench.is_exact("chords", 1)
    assert not bench.is_exact("milp-highs", 2)  # a MILP row is exact only where it proved it
    assert not bench.is_exact("auto", 1) and not bench.is_exact("auto", 4)  # auto = strips
    assert bench.is_exact("guillotine", 3) and not bench.is_exact("guillotine", 4)


def test_run_and_show(tmp_path):
    pytest.importorskip("matplotlib")
    samples = write_samples(tmp_path / "samples")
    out = tmp_path / "run"
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--samples", str(samples),
         "--k", "1", "4", "--method", "auto", "guillotine", "--out", str(out), "--images", "4"],
        capture_output=True, text=True, check=True,
    )
    assert "method=auto · k=1" in done.stdout
    assert "k_zero= 5" in done.stdout  # the table per k_zero (reference_stairs)
    assert "FAIL" not in done.stdout

    info = json.loads((out / "run.json").read_text())
    assert info["k"] == [1, 4]
    assert info["variants"]["auto"]["k=1"] == {"method": "strips", "compress": True}
    assert "commit" in info["code_version"]
    assert (out / "charts" / "k1.png").exists()

    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 13 * 2 * 2 and all(r["status"] == "ok" for r in rows)
    assert all(r["ok"] == "True" for r in rows if r["method"] == "guillotine" and r["k"] == "1")
    assert (out / "summary.txt").exists()
    assert "finished" in (out / "progress.txt").read_text()
    for name in ("worst", "best", "random"):
        assert (out / "png" / "all" / f"{name}_auto_k1.png").exists()
    # two sources (synthetic, reference): one folder each
    for group in ("synthetic", "reference"):
        assert (out / "png" / group / "worst_auto_k1.png").exists()

    shown = subprocess.run([sys.executable, str(SCRIPT), "show", str(out)],
                           capture_output=True, text=True, check=True)
    assert "method=auto · k=1" in shown.stdout
    assert "auto: {" in shown.stdout  # the options from run.json


def load_variants():
    load_benchmark()  # puts experiments/ on sys.path
    import variants
    return variants


def test_variants_write_every_option():
    variants = load_variants()
    for name, (method, options) in variants.VARIANTS.items():
        # a variant fixes all the options of its method, so its meaning never changes
        assert variants.full_options(method, options) == {"method": method, **options}, name


def test_resolve_variants_and_methods():
    variants = load_variants()
    method, options = variants.resolve("milp-scip")
    assert method == "milp" and options["backend"] == "scip" and options["time_limit"] == 60.0
    method, options = variants.resolve("milp-highs:time_limit=1")  # a variant + a one-off option
    assert method == "milp" and options["time_limit"] == 1 and options["backend"] == "highs"
    assert variants.resolve("auto") == ("auto", {})
    assert variants.resolve("strips:compress=False") == ("strips", {"compress": False})
    with pytest.raises(ValueError):
        variants.resolve("strips2.0")


def test_full_options_adds_the_defaults():
    variants = load_variants()
    assert variants.full_options("chords", {}) == {"method": "chords", "compress": True}
    assert variants.full_options("guillotine", {"compress": False}) == {
        "method": "guillotine", "compress": False}
    assert variants.full_options("auto", {}, k=2) == {"method": "strips", "compress": True}


def test_run_with_variants_and_charts(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    samples = write_samples(tmp_path / "samples")
    out = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--samples", str(samples), "--k", "2",
         "--method", "guillotine", "strips", "strips:compress=False", "--out", str(out),
         "--images", "0"],
        capture_output=True, text=True, check=True,
    )
    info = json.loads((out / "run.json").read_text())
    assert info["variants"]["strips"]["compress"] is True
    assert info["variants"]["strips:compress=False"]["compress"] is False
    assert (out / "charts" / "k2.png").exists()

    import shutil

    import plots
    other = tmp_path / "older_run"
    shutil.copytree(out, other)
    df = plots.load_runs(out, other)  # same names in two runs: the run name is appended
    assert {"strips (run)", "strips (older_run)"} <= set(df["variant"])


def test_colours_follow_variants_py():
    pytest.importorskip("pandas")
    load_benchmark()
    import plots
    alone = plots.styles(["milp-scip"])["milp-scip"]
    with_others = plots.styles(["strips", "guillotine", "milp-highs", "milp-scip"])["milp-scip"]
    assert alone == with_others  # the same colour whichever variants ran
    two_runs = plots.styles(["strips (run1)", "strips (run2)"])
    assert two_runs["strips (run1)"] != two_runs["strips (run2)"]


def test_same_as_finds_variants_that_compute_the_same():
    variants = load_variants()
    names = ["strips", "milp-highs", "milp-highs:threads=4", "milp-cpsat", "milp-cpsat:threads=4"]
    same = variants.same_as(names, [1, 2])
    assert same[("milp-highs:threads=4", 2)] == "milp-highs"  # threads is only used by cpsat
    assert ("milp-cpsat:threads=4", 2) not in same
    assert ("milp-highs", 1) not in same                       # another method


def test_options_used_is_right():
    """Guard for OPTIONS_USED: variants declared equal must really give the same rectangles.

    If this fails, a method started to use an option for some k and OPTIONS_USED in
    experiments/variants.py must be updated.
    """
    variants = load_variants()
    from rectapprox import solve
    pytest.importorskip("scipy")
    names = ["milp-highs", "milp-highs:threads=4"]
    matrices = [reference_stairs().M] + random_modules(10)
    checked = 0
    for k in (1, 2, 3):
        for spec, other in variants.same_as(names, [k]).items():
            spec = spec[0]
            for m in matrices:
                try:
                    a = solve(m, k, method=variants.resolve(spec)[0], **variants.resolve(spec)[1])
                except NotImplementedError:
                    break
                b = solve(m, k, method=variants.resolve(other)[0], **variants.resolve(other)[1])
                assert a == b, (spec, other, k)
                checked += 1
    assert checked > 0


def test_run_with_milp(tmp_path):
    """MILP rows: solver status, bound and size; 'too large' rows; the table vs the optimum."""
    pytest.importorskip("scipy")
    samples = write_samples(tmp_path / "samples")
    out = tmp_path / "run"
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--samples", str(samples), "--k", "4",
         "--method", "strips", "milp-highs", "milp-highs:max_variables=20", "--out", str(out), "--images", "0"],
        capture_output=True, text=True, check=True,
    )
    assert "vs the optimum · k=4" in done.stdout
    assert "too large for the MILP (skipped): milp-highs:max_variables=20 k=4" in done.stdout
    assert "FAIL" not in done.stdout
    with (out / "results.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "milp-highs"]
    assert rows and all(r["solver_status"] == "optimal" for r in rows)
    assert all(float(r["error_bound"]) == float(r["total"]) for r in rows)
    assert all(int(r["n_variables"]) > 0 for r in rows)


def _row(name, method, total, k=4, solver_status="", status="ok"):
    return {"name": name, "method": method, "k": str(k), "status": status, "total": str(total),
            "relative": str(total / 10), "time_ms": "1.0", "module_weight": "10",
            "solver_status": solver_status}


def test_compare_uses_only_the_samples_every_method_solved():
    """A method that skips the hardest sample must not get a better mean for it."""
    bench = load_benchmark()
    rows = [_row("easy", "strips", 1), _row("easy", "milp", 1, solver_status="optimal"),
            _row("hard", "strips", 9),  # the MILP skipped it (too large: no row with a result)
            _row("slow", "strips", 5), _row("slow", "milp", 10, solver_status="no_solution")]
    done = [r for r in rows if bench.has_result(r)]
    assert [r["name"] for r in done if r["method"] == "milp"] == ["easy"]
    text = bench.strip_colors("\n".join(bench.compare(done, [("strips", 4), ("milp", 4)])))
    assert "comparison · k=4 · 1 samples solved by every method" in text
    assert "left out: 2 samples not solved by every method (milp: 2)" in text
    strips_line = next(line for line in text.splitlines() if line.startswith("strips "))
    assert "10.0%" in strips_line  # the mean over 'easy' only, not over easy + hard + slow


def test_summary_lists_milp_without_solution_apart():
    bench = load_benchmark()
    base = {"source": "synthetic", "shape": "L", "group": "synthetic", "level": "mini",
            "k_zero": "2", "must_be_zero": "False", "ok": "True"}
    rows = [{**base, **_row("a", "milp", 1, solver_status="optimal")},
            {**base, **_row("b", "milp", 10, solver_status="no_solution")}]
    text = bench.strip_colors(bench.summarize(rows))
    assert "MILP found no solution in time (no result): milp k=4 (1 samples)" in text
    assert "100.0%" not in text  # the sample without a solution is not a 100 % error


def test_common_samples_per_k():
    pd = pytest.importorskip("pandas")
    import plots
    df = pd.DataFrame({"k": [3, 3, 3, 4, 4], "name": ["a", "a", "b", "a", "b"],
                       "variant": ["strips", "milp", "strips", "strips", "strips"]})
    common = plots.common_samples(df)
    assert sorted(zip(common["k"], common["name"], common["variant"])) == [
        (3, "a", "milp"), (3, "a", "strips"), (4, "a", "strips"), (4, "b", "strips")]
    assert common.attrs["left_out"] == {3: 1, 4: 0}


def test_optimum_from_exact_methods_and_the_milp():
    bench = load_benchmark()
    heuristic = [_row("a", "strips", 3), _row("b", "strips", 4), _row("c", "strips", 2)]
    others = [_row("a", "milp", 2, solver_status="optimal"),
              _row("b", "milp", 4, solver_status="time_limit"),  # not proven
              _row("c", "guillotine", 2, k=4)]                   # not exact for k = 4
    assert bench.proven_optimum(others, 4) == {"a": (2.0, 10.0)}
    assert bench.proven_optimum([_row("c", "guillotine", 2, k=3)], 3) == {"c": (2.0, 10.0)}
    text = bench.strip_colors("\n".join(bench._versus_optimum(heuristic + others, 4, ["strips"])))
    assert "1 samples with a proven optimum" in text
    assert "+10.00%" in text  # strips 3 vs optimum 2, module weight 10
    assert bench._versus_optimum(heuristic, 4, ["strips"]) == []


def test_best_known_marks_proven_optima():
    pd = pytest.importorskip("pandas")
    import plots
    bench = load_benchmark()
    df = pd.DataFrame({
        "name": ["a", "a", "b", "b", "c"], "k": [4, 4, 4, 4, 3],
        "method": ["strips", "milp", "strips", "milp", "guillotine"],
        "relative": [0.3, 0.2, 0.4, 0.5, 0.1],
        "solver_status": [None, "optimal", None, "time_limit", None]})
    best = plots.best_known(df, bench.is_exact)
    assert best.loc[("a", 4)].tolist() == [0.2, True, "MILP"]
    assert best.loc[("b", 4)].tolist() == [0.4, False, ""]     # nothing proven: best found
    assert best.loc[("c", 3)].tolist() == [0.1, True, "exact"]  # guillotine is exact for k <= 3
