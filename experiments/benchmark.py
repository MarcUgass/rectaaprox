"""Run solvers on sets of samples and evaluate the results.

Usage (from the project root):

    # one method
    .venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1
    # only some groups of shapes (random = free/kzero, families, realistic = cut/cutnotch)
    .venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1 \\
        --groups families realistic
    # several sources, k values and variants at once (compared side by side)
    .venv/bin/python experiments/benchmark.py run --samples samples/synthetic samples/floorset \\
        --k 1 2 3 --method guillotine strips beam
    # a variant with one-off options after a colon
    .venv/bin/python experiments/benchmark.py run --k 2 --method beam beam:beam_width=50
    # show the summary of a previous run again (no recomputation)
    .venv/bin/python experiments/benchmark.py show results/<run-folder>

``--method`` takes the names of ``experiments/variants.py`` (each one = a method of
``solve`` with all its options written out) or a method of ``solve`` (``auto``, ``exact``...).
If, for some k, a variant would compute exactly the same as an earlier one (they only differ
in options the method ignores for that k, see ``OPTIONS_USED`` in ``variants.py``), it is
not run: the summary says so ("same as another variant") and ``results.csv`` keeps a row
with ``status = "same as <variant>"`` and no result.

Each run writes to ``results/<date>_<time>_<methods>_k<ks>/`` (or ``--out``):
- ``run.json``: what was run (command, code version, every option of every variant,
  samples, k, Python/numpy versions), so an old run can always be interpreted;
- ``results.csv``: one row per sample x k x method (error, excess, defect, relative
  error, time, rectangles found...);
- ``summary.txt``: the summary printed in the terminal;
- ``progress.txt``: rewritten before every job while the run goes on (jobs done, elapsed
  time, a rough estimate of the time left, and the sample / k / method being solved), so a
  long run can be followed from another terminal: ``cat results/<run-folder>/progress.txt``;
  at the end it says "finished";
- ``png/<folder>/worst_<method>_k<k>.png`` and ``best_<method>_k<k>.png``: solutions drawn
  on top of the samples (the worst ones, and the best ones with error > 0), where
  ``<folder>`` is ``all`` (every sample) or a group of shapes (random, families,
  realistic, reference, floorset...); ``all/`` also has ``random_<method>_k<k>.png``;
- ``charts/k<k>.png``: the method comparison of ``plots.py`` (error vs time, time and error
  vs matrix size, error per group), one figure per k.

MILP variants (``milp-highs``, ``milp-scip``...) also fill ``solver_status`` ("optimal" when the
optimum is proven, "time_limit", "no_solution"), ``error_bound`` (no solution has less error)
and ``n_variables``. A model over ``max_variables`` is not solved: its row has
``status = "too large"`` and no result. A MILP that ran out of time before finding any
solution ("no_solution") has no result either: the summary lists it apart and leaves it out
of every table (it does not count as a 100 % error). When a MILP variant runs together with
other methods, the summary adds a table "vs the optimum": for every method, how far it is
from the optimum on the samples where it is proven (by an exact method, by ``guillotine`` up
to k = 3, or by a MILP that reached "optimal").

``--reference results/<run> ...`` takes proven optima (and best solutions found) from other
runs over the same samples, e.g. a slow MILP run: they enter the table "vs the optimum" and
the dashed "optimum" line of the charts without running the slow method again.

When several methods ran for the same k, the comparison table and the charts use only the
samples that **every** method solved (and say how many were left out), so that the means
are taken over the same samples: a method that skips the hardest samples would otherwise
look better than it is.
"""

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from rectapprox import Rectangle, evaluate, solve
from rectapprox.solve import default_method
from rectapprox.solvers.milp import milp_result
from samplegen.io import load_samples

sys.path.insert(0, str(Path(__file__).parent))  # variants.py and plots.py live next to this file
from variants import full_options, parse_spec, resolve, same_as  # noqa: E402

COLUMNS = [
    "source", "name", "shape", "group", "level", "N", "C", "k_zero", "k", "method", "status",
    "total", "excess", "defect", "relative", "module_weight", "time_ms", "n_rects",
    "rects", "must_be_zero", "ok", "solver_status", "error_bound", "n_variables",
]
LEVEL_ORDER = ["mini", "small", "medium", "large"]

# Groups of samples. Synthetic shapes are split in three; reference samples have their
# own group; external datasets use their source name (e.g. "floorset").
SYNTHETIC_GROUPS = ("random", "families", "realistic")
_FAMILY_GROUP = {"free": "random", "kzero": "random", "cut": "realistic", "cutnotch": "realistic"}


def group_of(source: str, shape: str) -> str:
    """Group of a sample: random / families / realistic / reference / <dataset name>."""
    if source == "reference":
        return "reference"
    if source != "synthetic":
        return source
    return _FAMILY_GROUP.get(re.sub(r"\d+$", "", shape), "families")


def _ranks(values) -> np.ndarray:
    """Ranks starting at 0; tied values share their average rank."""
    values = np.asarray(values, dtype=float)
    ranks = np.empty(len(values))
    ranks[values.argsort(kind="mergesort")] = np.arange(len(values))
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.bincount(inverse, weights=ranks) / counts)[inverse]


def spearman(x, y) -> float:
    """Spearman rank correlation (no scipy needed); NaN if it cannot be computed."""
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# --- Running ------------------------------------------------------------------------------

def encode_rects(rects: list[Rectangle]) -> str:
    """Rectangles as text: 'r1:r2,c1:c2;...' (Python-style bounds)."""
    return ";".join(f"{r.r1}:{r.r2},{r.c1}:{r.c2}" for r in rects)


def decode_rects(text: str) -> list[Rectangle]:
    rects = []
    for part in filter(None, text.split(";")):
        rows, cols = part.split(",")
        (r1, r2), (c1, c2) = (map(int, rows.split(":")), map(int, cols.split(":")))
        rects.append(Rectangle(r1, r2, c1, c2))
    return rects




def safe_name(spec: str) -> str:
    """Method label usable in file and folder names."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", spec).strip("-")


def base_row(sample, k: int, method: str) -> dict:
    """The columns that describe the sample, k and method (no result yet)."""
    return {
        "source": sample.source, "name": sample.name, "shape": sample.shape,
        "group": group_of(sample.source, sample.shape), "level": sample.level, "N": sample.n_rows, "C": sample.n_cols,
        "k_zero": sample.k_zero, "k": k, "method": method,
        "must_be_zero": k >= sample.k_zero,
    }


def run_one(sample, k: int, method: str) -> tuple[dict, list[Rectangle]]:
    """Solve one sample and evaluate the solution."""
    row = base_row(sample, k, method)
    start = time.perf_counter()
    name, options = resolve(method)
    try:
        if name == "milp":  # the detailed result: proven optimum or not, bound, size
            result = milp_result(sample.M, k, sample.A, **options)
            row.update(solver_status=result.status, n_variables=result.n_variables)
            if result.status == "too_large":
                row.update(status="too large", ok="")
                return row, []
            row.update(error_bound=result.error_bound)
            rects = result.rects
        else:
            rects = solve(sample.M, k, weights=sample.A, method=name, **options)
    except NotImplementedError:
        row.update(status="not implemented", ok="")
        return row, []
    elapsed = time.perf_counter() - start
    report = evaluate(sample.M, rects, sample.A)
    row.update(
        status="ok", total=report.total, excess=report.excess, defect=report.defect,
        relative=round(report.relative, 6), module_weight=report.module_weight,
        time_ms=round(elapsed * 1000, 3), n_rects=len(rects), rects=encode_rects(rects),
        ok=(report.total == 0) if row["must_be_zero"] else True,
    )
    return row, rects


def run(args) -> None:
    samples = []
    for folder in args.samples:
        found = load_samples(folder)
        if not found:
            sys.exit(f"No samples found in {folder} (generate them first)")
        samples += found
    if args.groups:
        samples = [s for s in samples if group_of(s.source, s.shape) in args.groups]
        if not samples:
            sys.exit(f"No samples in groups {args.groups}")
    ks = sorted(set(args.k))
    methods = list(dict.fromkeys(args.method))
    for method in methods:
        try:
            resolve(method)
        except ValueError as error:
            sys.exit(str(error))
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    labels = "_".join(safe_name(m) for m in methods)
    out = args.out or Path("results") / f"{stamp}_{labels}_k{''.join(map(str, ks))}"
    out.mkdir(parents=True, exist_ok=True)
    same = same_as(methods, ks)  # variants that would compute the same as an earlier one
    info = run_info(args, methods, ks, stamp, same)
    (out / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")

    rows, solutions = [], {}
    total_jobs = len(samples) * len(ks) * len(methods)
    done = 0
    started = time.perf_counter()
    for sample in samples:
        for k in ks:
            for method in methods:
                write_progress(out, done, total_jobs, started, f"{sample.name} · k={k} · {method}")
                if (method, k) in same:  # not run: a row that says which variant it equals
                    rows.append({**base_row(sample, k, method),
                                 "status": f"same as {same[(method, k)]}", "ok": ""})
                    done += 1
                    continue
                row, rects = run_one(sample, k, method)
                rows.append(row)
                solutions[(sample.name, k, method)] = rects
                done += 1
                if sys.stderr.isatty() and (done % 20 == 0 or done == total_jobs):
                    print(f"\r  {done}/{total_jobs}", end="", file=sys.stderr, flush=True)
    if sys.stderr.isatty():
        print(file=sys.stderr)
    write_progress(out, done, total_jobs, started, None)

    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    groups = f" · groups={args.groups}" if args.groups else ""
    reference = reference_rows(args.reference or [])
    text = summarize(rows, title=f"{', '.join(map(str, args.samples))}{groups} · k={ks} · {methods}",
                     reference=reference)
    (out / "summary.txt").write_text(strip_colors(text), encoding="utf-8")
    print(text)

    if args.images > 0:
        by_name = {s.name: s for s in samples}
        draw_sheets(rows, by_name, solutions, out / "png", args.images, args.seed)
    if args.charts:
        draw_charts(out)
    print(f"\nresults → {out}")


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def write_progress(out: Path, done: int, total: int, started: float, current: str | None) -> None:
    """Rewrite ``progress.txt``: jobs done, elapsed time, rough time left, current job."""
    elapsed = time.perf_counter() - started
    lines = [f"{done}/{total} jobs ({done / total:.1%}) · elapsed {_duration(elapsed)}"]
    if current is None:
        lines.append("finished")
    else:
        if done:
            # rough: assumes the remaining jobs take as long on average as the ones done
            lines.append(f"time left (rough estimate): {_duration(elapsed / done * (total - done))}")
        lines.append(f"now: {current} (since {datetime.now():%H:%M:%S})")
    (out / "progress.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def code_version() -> dict:
    """Git commit of the code and whether the library or experiments had uncommitted changes."""
    root = Path(__file__).parent.parent
    def git(*cmd):
        return subprocess.run(["git", *cmd], cwd=root, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "--short", "HEAD")
        changed = bool(git("status", "--porcelain", "--", "src", "experiments"))
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "uncommitted_changes": None}
    return {"commit": commit, "uncommitted_changes": changed}


def run_info(args, methods: list[str], ks: list[int], stamp: str, same: dict | None = None) -> dict:
    """Contents of run.json: everything needed to know what a run measured."""
    variants = {}
    for spec in methods:
        name, options = resolve(spec)
        if name == "auto":  # the method it uses depends on k
            variants[spec] = {f"k={k}": full_options(name, options, k) for k in ks}
        else:
            variants[spec] = full_options(name, options)
    return {
        "date": stamp,
        "command": "benchmark.py " + " ".join(getattr(args, "argv", None) or sys.argv[1:]),
        "code_version": code_version(),
        "variants": variants,
        # variants not run for some k because they compute exactly the same as another one
        "same_as": {spec: {f"k={k}": other for (s, k), other in (same or {}).items() if s == spec}
                    for spec in dict.fromkeys(s for s, _ in (same or {}))},
        "samples": [str(p) for p in args.samples],
        # other runs whose proven optima / best solutions are used as a reference
        "reference": [str(p) for p in (getattr(args, "reference", None) or [])],
        "groups": args.groups,
        "k": ks,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "system": f"{platform.system()} {platform.machine()}",
                        "cpus": os.cpu_count()},
    }


def reference_folders(out: Path) -> list[Path]:
    """The ``reference`` runs listed in ``out/run.json`` (if any)."""
    info = Path(out) / "run.json"
    if not info.exists():
        return []
    return [Path(p) for p in json.loads(info.read_text(encoding="utf-8")).get("reference", [])]


def reference_rows(folders) -> list[dict]:
    """Rows of the reference runs (``--reference``)."""
    return [r for folder in folders for r in read_rows(folder)]


def charts_exclude(out: Path) -> dict[int, list[str]]:
    """Variants to leave out of the charts, per k (``charts_exclude`` in ``out/run.json``)."""
    info = Path(out) / "run.json"
    if not info.exists():
        return {}
    data = json.loads(info.read_text(encoding="utf-8"))
    return {int(k): list(methods) for k, methods in data.get("charts_exclude", {}).items()}


def _still_exists(method: str) -> bool:
    """False for a variant that has been deleted from variants.py (and is no method)."""
    try:
        resolve(method)
        return True
    except ValueError:
        return False


def draw_charts(out: Path) -> None:
    """charts/k<k>.png with plots.py (needs matplotlib and pandas).

    The dashed "optimum" line comes from the proven optima of this run and of its reference
    runs (where none is proven for a sample, the best solution found is used). For a k where
    only some samples have a proven optimum, ``charts/optimum_proven/`` and
    ``charts/optimum_unknown/`` show the two parts apart. Variants deleted from
    ``variants.py`` (e.g. ``greedy``, ``chords-keep``) are left out of the charts, and so are
    the ones listed in ``charts_exclude`` of ``run.json``, per k: ``{"4": ["guillotine"]}``
    (their solutions still count for the best one found in the dashed line).
    """
    try:
        import pandas as pd
        import plots
    except ImportError:
        print("(pandas/matplotlib not installed: no charts; pip install -e '.[experiments]')")
        return
    df = plots.load_runs(out)
    removed = sorted(m for m in df["method"].unique() if not _still_exists(m))
    if removed:  # deleted variants: their rows stay in results.csv, not in the charts
        print(f"(charts without deleted variants: {', '.join(removed)})")
        df = df[~df["method"].isin(removed)]
    folders = reference_folders(out)
    every = pd.concat([df] + [plots.load_runs(f) for f in folders], ignore_index=True)
    best = plots.best_known(every, is_exact)
    for k, methods in charts_exclude(out).items():
        print(f"(charts of k={k} without: {', '.join(methods)})")
        df = df[~((df["k"] == k) & df["method"].isin(methods))]
    common = plots.common_samples(df)
    plots.save_charts(common, out / "charts", best=best)
    # where only some samples have a proven optimum, also the two parts apart
    for name, part in plots.split_by_optimum(common, best).items():
        plots.save_charts(part, out / "charts" / name, best=best)


# --- Summary ------------------------------------------------------------------------------

def has_result(row: dict) -> bool:
    """True if the row has a solution to evaluate (a MILP with no solution found has none)."""
    return row["status"] == "ok" and row.get("solver_status") != "no_solution"


def _color(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


def strip_colors(text: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", text)


def _kind(row: dict) -> str:
    """Group for the summary: shape family without its parameter, or k_zero for datasets."""
    if row["source"] in ("synthetic", "reference"):
        return re.sub(r"\d+$", "", str(row["shape"]))
    return f"k_zero={row['k_zero']}"


def _table(header: list[str], lines: list[list[str]]) -> str:
    widths = [max(len(strip_colors(str(x))) for x in col) for col in zip(header, *lines)]
    def fmt(cells):
        return "  ".join(str(c) + " " * (w - len(strip_colors(str(c)))) for c, w in zip(cells, widths))
    return "\n".join([fmt(header), fmt(["-" * w for w in widths])] + [fmt(l) for l in lines])


def is_exact(method: str, k: int) -> bool:
    """True if the method guarantees the optimum for this k ('exact', 'guillotine' up to k = 3,
    or 'auto' using one of them)."""
    try:
        name, _ = resolve(method)
    except ValueError:  # a name from an old run that is no longer a variant
        name, _ = parse_spec(method)
    if name == "auto":
        try:
            name = default_method(int(k))
        except NotImplementedError:
            return False
    return name == "exact" or (name == "guillotine" and int(k) <= 3)


def _stats_line(label: str, group: list[dict]) -> list[str]:
    """Summary of a group of rows of the same method and k.

    For samples with k >= k_zero a perfect cover exists. Exact methods must find it, so a
    miss is a bug (red FAIL). Heuristics may miss it; for them it is a quality figure
    ("perfect 81/88"), shown without colour.
    """
    rel = [float(r["relative"]) for r in group]
    times = [float(r["time_ms"]) for r in group]
    checked = [r for r in group if str(r["must_be_zero"]) == "True"]
    perfect = [r for r in checked if str(r["ok"]) == "True"]
    # a MILP row is exact only where it proved the optimum
    proven = [r for r in group if r.get("solver_status")]
    exact = (is_exact(group[0]["method"], group[0]["k"])
             or (proven and all(r["solver_status"] == "optimal" for r in proven)))
    if not checked:
        check = "—"
    elif exact:
        check = (_color(f"{len(checked)}/{len(checked)} ✓", "32") if len(perfect) == len(checked)
                 else _color(f"{len(checked) - len(perfect)} FAIL / {len(checked)}", "31;1"))
    else:
        check = f"perfect {len(perfect)}/{len(checked)}"
    return [label, str(len(group)), f"{mean(rel):.1%}", f"{max(rel):.1%}", check,
            f"{mean(times):.1f}", f"{max(times):.1f}"]


def summarize(rows: list[dict], title: str = "", reference: list[dict] = ()) -> str:
    """Text summary of a run. ``reference``: rows of other runs (see ``--reference``)."""
    header = ["group", "n", "rel. error", "max", "error=0 when k≥k_zero", "ms mean", "ms max"]
    # exact methods: must reach error 0 (FAIL = bug); heuristics: how often they do
    out = [title] if title else []
    skipped = [r for r in rows if r["status"] == "not implemented"]
    if skipped:
        combos = sorted({(r["method"], int(r["k"])) for r in skipped})
        out.append(_color("not implemented (skipped): "
                          + ", ".join(f"{m} k={k}" for m, k in combos), "33"))
    too_large = defaultdict(int)
    for r in rows:
        if r["status"] == "too large":
            too_large[(r["method"], int(r["k"]))] += 1
    if too_large:
        out.append(_color("too large for the MILP (skipped): "
                          + ", ".join(f"{m} k={k} ({n} samples)" for (m, k), n in sorted(too_large.items())),
                          "33"))
    no_solution = defaultdict(int)
    for r in rows:
        if r["status"] == "ok" and not has_result(r):
            no_solution[(r["method"], int(r["k"]))] += 1
    if no_solution:
        out.append(_color("MILP found no solution in time (no result): "
                          + ", ".join(f"{m} k={k} ({n} samples)" for (m, k), n in sorted(no_solution.items())),
                          "33"))
    same = sorted({(r["method"], int(r["k"]), r["status"][len("same as "):]) for r in rows
                   if str(r["status"]).startswith("same as ")}, key=lambda c: (c[1], c[0]))
    if same:
        out.append(_color("same as another variant (not run): "
                          + ", ".join(f"{m} k={k} = {other}" for m, k, other in same), "33"))
    done = [r for r in rows if has_result(r)]
    combos = sorted({(r["method"], int(r["k"])) for r in done}, key=lambda c: (c[1], c[0]))
    for method, k in combos:
        group = [r for r in done if r["method"] == method and int(r["k"]) == k]
        out.append(f"\n=== method={method} · k={k} ===")
        statuses = [r.get("solver_status") for r in rows if r["method"] == method
                    and int(r["k"]) == k and r.get("solver_status")]
        if statuses:
            counts = {s: statuses.count(s) for s in ("optimal", "time_limit", "no_solution", "too_large")}
            out.append("MILP: " + " · ".join(f"{s} {n}" for s, n in counts.items() if n)
                       + f"  (optimum proven in {counts['optimal']}/{len(statuses)})")
        out.append(_level_group_table(group))
        out.append(_correlation_line(group))
        out.append("")
        by_level = defaultdict(list)
        for r in group:
            by_level[(r["source"], r["level"])].append(r)
        level_lines = [_stats_line(f"{src} · {lvl}", by_level[(src, lvl)])
                       for src, lvl in sorted(by_level, key=lambda x: (x[0], LEVEL_ORDER.index(x[1])))]
        level_lines.append(_stats_line("TOTAL", group))
        out.append(_table(header, level_lines))
        by_kind = defaultdict(list)
        for r in group:
            by_kind[_kind(r)].append(r)
        out.append("")
        out.append(_table(header, [_stats_line(kind, by_kind[kind]) for kind in sorted(by_kind)]))
    out += compare(done, combos, reference)
    return "\n".join(out)


def _group(row: dict) -> str:
    return row.get("group") or group_of(row["source"], str(row["shape"]))


def _group_order(groups) -> list[str]:
    known = [g for g in SYNTHETIC_GROUPS + ("reference",) if g in groups]
    return known + sorted(g for g in groups if g not in known)


def _level_group_table(group: list[dict]) -> str:
    """Mean relative error per size level (columns) and group of samples (rows)."""
    cells = defaultdict(list)
    for r in group:
        cells[(_group(r), r["level"])].append(float(r["relative"]))
    levels = [lv for lv in LEVEL_ORDER if any(lv == key[1] for key in cells)]
    lines = []
    for g in _group_order({key[0] for key in cells}):
        line = [g]
        for lv in levels:
            values = cells.get((g, lv))
            line.append(f"{mean(values):.0%} ({len(values)})" if values else "—")
        lines.append(line)
    return "mean relative error · group × size level (n)\n" + _table(["group"] + levels, lines)


def _correlation_line(group: list[dict]) -> str:
    """Spearman correlation between k_zero and the relative error, overall and per group."""
    def corr(rows):
        value = spearman([int(r["k_zero"]) for r in rows], [float(r["relative"]) for r in rows])
        return "—" if value != value else f"{value:.2f}"  # NaN check
    by_group = defaultdict(list)
    for r in group:
        by_group[_group(r)].append(r)
    parts = [f"{g} {corr(by_group[g])}" for g in _group_order(by_group) if len(by_group[g]) >= 3]
    return f"Spearman k_zero–error: {corr(group)}" + (f"  ({' · '.join(parts)})" if parts else "")


def compare(done: list[dict], combos, reference: list[dict] = ()) -> list[str]:
    """Side-by-side table when several methods ran for the same k.

    Only the samples that every method solved enter the table, so that every mean is taken
    over the same samples (a method that skips the hardest ones, like a MILP over
    ``max_variables``, would otherwise look better). The samples left out are counted.
    """
    out = []
    for k in sorted({c[1] for c in combos}):
        methods = [m for m, kk in combos if kk == k]
        if len(methods) < 2:
            continue
        solved = defaultdict(dict)  # sample name -> method -> row
        for r in done:
            if int(r["k"]) == k:
                solved[r["name"]][r["method"]] = r
        common = [name for name, by_method in solved.items() if len(by_method) == len(methods)]
        wins = defaultdict(int)
        ties = 0
        for name in common:
            errors = {m: float(row["total"]) for m, row in solved[name].items()}
            best = min(errors.values())
            winners = [m for m, e in errors.items() if e == best]
            if len(winners) > 1:
                ties += 1
            else:
                wins[winners[0]] += 1
        out.append(f"\n=== comparison · k={k} · {len(common)} samples solved by every method"
                   f" (ties: {ties}) ===")
        missing = {m: sum(m not in by_method for by_method in solved.values()) for m in methods}
        if len(common) < len(solved):
            out.append(f"left out: {len(solved) - len(common)} samples not solved by every method ("
                       + ", ".join(f"{m}: {n}" for m, n in missing.items() if n) + ")")
        if common:
            lines = []
            for m in methods:
                group = [solved[name][m] for name in common]
                lines.append([m, f"{mean(float(r['relative']) for r in group):.1%}",
                              f"{mean(float(r['time_ms']) for r in group):.1f}", str(wins[m])])
            out.append(_table(["method", "rel. error", "ms mean", "wins"], lines))
        out += _versus_optimum(done, k, methods, reference)
    return out


def proven_optimum(rows, k: int) -> dict:
    """{sample name: (optimal error, module weight)} from the rows that prove it for this k:
    a MILP that reached "optimal", or a method that is always exact for k (``is_exact``)."""
    optimum = {}
    for r in rows:
        if int(r["k"]) != k or not has_result(r):
            continue
        status = r.get("solver_status")
        if status == "optimal" or (not status and is_exact(r["method"], k)):
            optimum[r["name"]] = (float(r["total"]), float(r["module_weight"]))
    return optimum


def read_rows(folder: Path) -> list[dict]:
    """The rows of ``results.csv`` in a run folder."""
    with (Path(folder) / "results.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _versus_optimum(done: list[dict], k: int, methods: list[str], reference=()) -> list[str]:
    """How far every method is from the optimum, on the samples where it is proven (here
    or in the reference runs)."""
    names = {r["name"] for r in done if int(r["k"]) == k}
    optimum = {n: v for n, v in proven_optimum(reference, k).items() if n in names}
    optimum.update(proven_optimum(done, k))
    if not optimum:
        return []
    lines = []
    for m in methods:
        group = [r for r in done if int(r["k"]) == k and r["method"] == m and r["name"] in optimum]
        if not group:
            continue
        gaps = [(float(r["total"]) - optimum[r["name"]][0]) / optimum[r["name"]][1] for r in group]
        hits = sum(g <= 1e-9 for g in gaps)
        lines.append([m, str(len(group)), f"{hits}/{len(group)}", f"{mean(gaps):+.2%}", f"{max(gaps):+.2%}"])
    source = " (here or in the reference runs)" if reference else ""
    return [f"\n=== vs the optimum · k={k} ({len(optimum)} samples with a proven optimum{source}) ===",
            _table(["method", "n", "optimal", "mean gap", "max gap"], lines),
            "(gap = error − optimal error, relative to the module weight)"]


def show(args) -> None:
    path = args.run / "results.csv"
    if not path.exists():
        sys.exit(f"{path} not found")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    info = args.run / "run.json"
    if info.exists():
        data = json.loads(info.read_text(encoding="utf-8"))
        version = data.get("code_version", {})
        print(f"code: {version.get('commit')}"
              + (" + uncommitted changes" if version.get("uncommitted_changes") else ""))
        for spec, options in data.get("variants", {}).items():
            print(f"  {spec}: {options}")
    else:
        print("(no run.json: run made before variants existed; 'beam' there = score gain)")
    print(summarize(rows, title=str(args.run), reference=reference_rows(reference_folders(args.run))))


# --- Images -------------------------------------------------------------------------------

RECT_COLORS = ["#4e79a7", "#59a14f", "#b07aa1", "#76b7b2", "#edc948", "#9c755f"]
EXCESS_COLOR = "#e15759"  # 0 covered
DEFECT_COLOR = "#f28e2b"  # 1 left out


def _draw_solution(ax, sample, rects, row) -> None:
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle as Patch

    m = sample.M
    image = np.ones(m.shape + (3,))
    image[m] = to_rgb("#dddddd")  # module cells (overwritten below if covered)
    covered = np.zeros(m.shape, dtype=bool)
    for i, r in enumerate(rects):
        block = image[r.slices]
        block[m[r.slices]] = to_rgb(RECT_COLORS[i % len(RECT_COLORS)])
        covered[r.slices] = True
    image[covered & ~m] = to_rgb(EXCESS_COLOR)
    image[m & ~covered] = to_rgb(DEFECT_COLOR)
    ax.imshow(image, interpolation="nearest")
    for i, r in enumerate(rects):
        ax.add_patch(Patch((r.c1 - 0.5, r.r1 - 0.5), r.width, r.height, fill=False,
                           edgecolor="black", linewidth=1.2))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{sample.name}\nk={row['k']} · error {row['total']} ({float(row['relative']):.0%})",
                 fontsize=7)


def _sheet(items, title: str, path: Path, columns: int = 6) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    n_rows = max(1, -(-len(items) // columns))
    fig, axes = plt.subplots(n_rows, columns, figsize=(columns * 2.4, n_rows * 2.6 + 0.6),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (sample, rects, row) in zip(axes.flat, items):
        ax.axis("on")
        _draw_solution(ax, sample, rects, row)
    fig.suptitle(title, fontsize=11)
    fig.legend(handles=[Patch(color=RECT_COLORS[0], label="covered module cell"),
                        Patch(color=EXCESS_COLOR, label="covered empty cell (excess)"),
                        Patch(color=DEFECT_COLOR, label="module cell left out (defect)")],
               loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def _worst(rows: list[dict], n: int) -> list[dict]:
    """The n samples with the largest relative error."""
    return sorted(rows, key=lambda r: -float(r["relative"]))[:n]


def _best(rows: list[dict], n: int) -> list[dict]:
    """The n samples with the smallest relative error that is still above 0.

    Samples solved perfectly are left out: they are usually trivial (rectangles).
    """
    return sorted((r for r in rows if float(r["total"]) > 0), key=lambda r: float(r["relative"]))[:n]


def draw_sheets(rows, samples_by_name, solutions, folder: Path, n: int, seed: int) -> None:
    """Image sheets in ``folder/all/`` (every sample) and ``folder/<group>/`` (one group).

    Each folder has ``worst_<method>_k<k>.png`` and ``best_<method>_k<k>.png``; ``all/``
    also has ``random_<method>_k<k>.png``.
    """
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("(matplotlib not installed: no images; pip install -e '.[experiments]')")
        return
    rng = np.random.default_rng(seed)
    done = [r for r in rows if has_result(r)]
    for method, k in sorted({(r["method"], r["k"]) for r in done}):
        rows_mk = [r for r in done if r["method"] == method and r["k"] == k]
        picks = [rows_mk[i] for i in rng.choice(len(rows_mk), size=min(n // 2, len(rows_mk)), replace=False)]
        sheets = [("all", "worst", _worst(rows_mk, n)), ("all", "best", _best(rows_mk, n)),
                  ("all", "random", picks)]
        for g in _group_order({_group(r) for r in rows_mk}):
            members = [r for r in rows_mk if _group(r) == g]
            sheets += [(g, "worst", _worst(members, n)), (g, "best", _best(members, n))]
        for subfolder, label, chosen in sheets:
            if not chosen:
                continue
            items = [(samples_by_name[r["name"]], solutions[(r["name"], k, method)], r) for r in chosen]
            best_note = " (error > 0)" if label == "best" else ""
            _sheet(items, f"{label}{best_note} · {subfolder} · method={method} · k={k}",
                   folder / subfolder / f"{label}_{safe_name(method)}_k{k}.png")


# --- Command line -------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run and evaluate solvers on samples.")
    commands = parser.add_subparsers(dest="command", required=True)

    r = commands.add_parser("run", help="run solvers and evaluate them")
    r.add_argument("--samples", type=Path, nargs="+", default=[Path("samples/synthetic")],
                   help="sample folders (default: samples/synthetic)")
    r.add_argument("--k", type=int, nargs="+", default=[1], help="k values (default: 1)")
    r.add_argument("--method", nargs="+", default=["auto"],
                   help="variants of experiments/variants.py or methods of solve (default: "
                        "auto); options after a colon, e.g. beam:beam_width=20")
    r.add_argument("--groups", nargs="+",
                   help="only these groups: random families realistic reference, or a dataset "
                        "name such as floorset (default: all)")
    r.add_argument("--out", type=Path, help="output folder (default: results/<date>_...)")
    r.add_argument("--images", type=int, default=24,
                   help="worst samples to draw per method and k (0 = no images; default 24)")
    r.add_argument("--seed", type=int, default=0, help="seed for the random image sample")
    r.add_argument("--reference", type=Path, nargs="+",
                   help="other runs (results/...) over the same samples whose proven optima are "
                        "used in the table 'vs the optimum' and the charts (e.g. a slow MILP run)")
    r.add_argument("--no-charts", dest="charts", action="store_false",
                   help="do not draw charts/k<k>.png")
    r.set_defaults(func=run)

    s = commands.add_parser("show", help="print the summary of a previous run")
    s.add_argument("run", type=Path, help="run folder (results/...)")
    s.set_defaults(func=show)

    args = parser.parse_args(argv)
    args.argv = list(argv) if argv is not None else sys.argv[1:]
    args.func(args)


if __name__ == "__main__":
    main()
