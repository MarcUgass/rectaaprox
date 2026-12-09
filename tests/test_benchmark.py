"""Quick end-to-end test of experiments/benchmark.py on a few samples."""

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rectapprox import Rectangle
from samplegen.generate import generate_all
from samplegen.io import load_samples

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


def test_parse_spec():
    bench = load_benchmark()
    assert bench.parse_spec("beam") == ("beam", {})
    assert bench.parse_spec("beam:score=gain,beam_width=20") == (
        "beam", {"score": "gain", "beam_width": 20})
    assert bench.safe_name("beam:score=gain") == "beam-score-gain"


def test_is_exact():
    bench = load_benchmark()
    assert bench.is_exact("exact", 2) and bench.is_exact("auto", 1)
    assert not bench.is_exact("beam", 2) and not bench.is_exact("beam:score=gain", 2)
    assert bench.is_exact("auto", 3)
    assert not bench.is_exact("auto", 4)  # no method for k=4 yet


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
         "--k", "1", "4", "--out", str(out), "--images", "4"],
        capture_output=True, text=True, check=True,
    )
    assert "method=auto · k=1" in done.stdout
    assert "group × size level" in done.stdout
    assert "Spearman k_zero–error" in done.stdout
    assert "not implemented (skipped): auto k=4" in done.stdout
    assert "FAIL" not in done.stdout

    info = json.loads((out / "run.json").read_text())
    assert info["k"] == [1, 4]
    assert info["variants"]["auto"]["k=1"] == {"method": "exact", "k1_algorithm": "kadane", "compress": True}
    assert "commit" in info["code_version"]
    assert (out / "charts" / "k1.png").exists()  # k=3 has no solved rows: no chart

    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    solved = [r for r in rows if r["status"] == "ok"]
    assert len(solved) == len(rows) / 2  # k=4 is not implemented yet
    assert all(r["ok"] == "True" for r in solved)
    assert (out / "summary.txt").exists()
    assert "finished" in (out / "progress.txt").read_text()
    for name in ("worst", "best", "random"):
        assert (out / "png" / "all" / f"{name}_auto_k1.png").exists()
    for group in ("random", "families", "realistic"):
        assert (out / "png" / group / "worst_auto_k1.png").exists()
        assert (out / "png" / group / "best_auto_k1.png").exists()

    shown = subprocess.run([sys.executable, str(SCRIPT), "show", str(out)],
                           capture_output=True, text=True, check=True)
    assert "method=auto · k=1" in shown.stdout
    assert "auto: {" in shown.stdout  # the options from run.json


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
    method, options = variants.resolve("beam-plain")
    assert method == "beam" and options["score"] == "gain" and options["beam_width"] == 10
    method, options = variants.resolve("beam:beam_width=50")  # a variant + a one-off option
    assert method == "beam" and options["beam_width"] == 50 and options["score"] == "optimistic"
    assert variants.resolve("auto") == ("auto", {})
    with pytest.raises(ValueError):
        variants.resolve("beam2.0")


def test_full_options_adds_the_defaults():
    variants = load_variants()
    full = variants.full_options("beam", {"beam_width": 3})
    assert full["beam_width"] == 3 and full["score"] == "optimistic"
    assert variants.full_options("auto", {}, k=2) == {"method": "exact", "k1_algorithm": "kadane", "compress": True}


def test_run_with_variants_and_charts(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    samples = tmp_path / "samples"
    generate_all(samples, copies=1, levels=["mini"])
    out = tmp_path / "run"
    subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--samples", str(samples), "--k", "2",
         "--method", "exact", "beam", "beam-plain", "--out", str(out), "--images", "0"],
        capture_output=True, text=True, check=True,
    )
    info = json.loads((out / "run.json").read_text())
    assert info["variants"]["beam"]["score"] == "optimistic"
    assert info["variants"]["beam-plain"]["score"] == "gain"
    assert (out / "charts" / "k2.png").exists()

    import shutil

    import plots
    other = tmp_path / "older_run"
    shutil.copytree(out, other)
    df = plots.load_runs(out, other)  # same names in two runs: the run name is appended
    assert {"beam (run)", "beam (older_run)"} <= set(df["variant"])


def test_colours_follow_variants_py():
    pytest.importorskip("pandas")
    load_benchmark()
    import plots
    alone = plots.styles(["exact-brute"])["exact-brute"]
    with_others = plots.styles(["beam", "exact", "milp-highs", "exact-brute"])["exact-brute"]
    assert alone == with_others  # the same colour whichever variants ran
    two_runs = plots.styles(["beam (run1)", "beam (run2)"])
    assert two_runs["beam (run1)"] != two_runs["beam (run2)"]


def test_same_as_finds_variants_that_compute_the_same():
    variants = load_variants()
    same = variants.same_as(["exact", "exact-brute", "beam", "beam-plain", "milp-highs"], [1, 2])
    assert same[("exact-brute", 2)] == "exact"     # k1_algorithm is not used with k = 2
    assert ("exact-brute", 1) not in same          # but it is with k = 1
    assert same[("beam-plain", 1)] == "beam"       # k = 1: no lookahead, no pruning
    assert ("beam-plain", 2) not in same
    assert ("milp-highs", 1) not in same           # another method


def test_options_used_is_right():
    """Guard for OPTIONS_USED: variants declared equal must really give the same rectangles.

    If this fails, a method started to use an option for some k and OPTIONS_USED in
    experiments/variants.py must be updated.
    """
    variants = load_variants()
    from rectapprox import solve
    from samplegen.reference import reference_stairs
    names = list(variants.VARIANTS) + ["beam:beam_width=3", "beam-plain:beam_width=50"]
    matrices = [reference_stairs().M] + [s.M for s in load_samples("samples/synthetic", level="mini")[:30]]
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
    samples = tmp_path / "samples"
    generate_all(samples, copies=1, levels=["mini"])
    out = tmp_path / "run"
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--samples", str(samples), "--k", "4",
         "--method", "beam", "milp-highs", "milp-highs:max_variables=20", "--out", str(out), "--images", "0"],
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
    rows = [_row("easy", "beam", 1), _row("easy", "milp", 1, solver_status="optimal"),
            _row("hard", "beam", 9),  # the MILP skipped it (too large: no row with a result)
            _row("slow", "beam", 5), _row("slow", "milp", 10, solver_status="no_solution")]
    done = [r for r in rows if bench.has_result(r)]
    assert [r["name"] for r in done if r["method"] == "milp"] == ["easy"]
    text = bench.strip_colors("\n".join(bench.compare(done, [("beam", 4), ("milp", 4)])))
    assert "comparison · k=4 · 1 samples solved by every method" in text
    assert "left out: 2 samples not solved by every method (milp: 2)" in text
    beam_line = next(line for line in text.splitlines() if line.startswith("beam "))
    assert "10.0%" in beam_line  # the mean over 'easy' only, not over easy + hard + slow


def test_summary_lists_milp_without_solution_apart():
    bench = load_benchmark()
    base = {"source": "synthetic", "shape": "L", "group": "families", "level": "mini",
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
                       "variant": ["beam", "milp", "beam", "beam", "beam"]})
    common = plots.common_samples(df)
    assert sorted(zip(common["k"], common["name"], common["variant"])) == [
        (3, "a", "beam"), (3, "a", "milp"), (4, "a", "beam"), (4, "b", "beam")]
    assert common.attrs["left_out"] == {3: 1, 4: 0}
