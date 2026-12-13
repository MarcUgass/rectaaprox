"""Charts comparing methods, one figure per k (used by benchmark.py and the notebooks).

Each figure has four panels:

(a) error vs time      mean relative error against mean time: which method pays off
(b) time vs size       time against matrix size N·C: how the time grows
(c) error per group    mean relative error per group of samples: where each method fails
(d) error vs size      relative error against N·C: does it get worse with size?

In (b) and (d) every sample is a faint dot and each method has a line with the median
per size range. A method keeps the same colour and marker in every figure.

Optionally (``best=best_known(...)``) a dashed black line marks the **optimum** in the error
panels (a), (c) and (d): the proven optimum of each sample (an exact method, or a MILP that
reached "optimal", in this run or a reference run) or, where none is proven, the best
solution found by any method. The legend says how many are proven.

To compare means over the same samples, pass the rows through ``common_samples`` first
(``benchmark.py`` does): for every k it keeps only the samples that every method solved.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# fixed order: the first method seen gets the first colour, and so on (never cycled)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
          "#8c564b", "#5f6b7a", "#0aa2c0", "#9e9a00", "#b3007d", "#1b3a8a", "#7cb342", "#d4a373"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
GROUP_ORDER = ["random", "families", "realistic", "reference"]


def load_runs(*folders) -> pd.DataFrame:
    """Rows of one or several ``results/<run>/results.csv`` (solved rows only).

    Solved = ``status == "ok"`` and, for a MILP, a solution was found (a MILP that ran out
    of time with no solution has no result to evaluate).

    Column ``variant`` = the method label; if the same label appears in several runs it
    gets the run date appended (an old ``beam`` may not be today's ``beam``).
    ``df.attrs["runs"]`` keeps the ``run.json`` of each folder (when it exists).
    """
    frames, infos = [], {}
    for folder in map(Path, folders):
        frame = pd.read_csv(folder / "results.csv")
        frame["run"] = folder.name
        frames.append(frame)
        info = folder / "run.json"
        infos[folder.name] = json.loads(info.read_text()) if info.exists() else None
    df = pd.concat(frames, ignore_index=True)
    solved = df["status"] == "ok"
    if "solver_status" in df:
        solved &= df["solver_status"] != "no_solution"
    df = df[solved].copy()
    df["cells"] = df["N"] * df["C"]
    runs_per_label = df.groupby("method")["run"].nunique()
    repeated = df["method"].map(runs_per_label) > 1
    df["variant"] = df["method"]
    df.loc[repeated, "variant"] = df["method"] + " (" + df["run"].str[:16] + ")"
    df.attrs["runs"] = infos
    return df


def common_samples(df: pd.DataFrame) -> pd.DataFrame:
    """For every k, only the samples that every variant (of that k) solved.

    So that the means of different variants are taken over the same samples: a variant
    that skips the hardest samples (a MILP over ``max_variables``) would otherwise look
    better. ``df.attrs["left_out"]`` = {k: samples solved by some variant but not all}.
    """
    parts, left_out = [], {}
    for k, data in df.groupby("k"):
        solved_by = data.groupby("name")["variant"].nunique()
        keep = solved_by.index[solved_by == data["variant"].nunique()]
        parts.append(data[data["name"].isin(keep)])
        left_out[int(k)] = int(len(solved_by) - len(keep))
    out = pd.concat(parts) if parts else df.iloc[:0]
    out.attrs = {**df.attrs, "left_out": left_out}
    return out


def best_known(df: pd.DataFrame, is_exact) -> pd.DataFrame:
    """Lowest relative error of every (sample, k), and whether it is a proven optimum.

    ``df``: rows of one or several runs (``load_runs``). ``is_exact(method, k)``: True if the
    method is always optimal for k. A MILP row proves the optimum when ``solver_status`` is
    "optimal". Index (name, k); columns ``relative``, ``proven`` and ``source`` (who proved
    it: "MILP" or "exact"; empty when nothing is proven).
    """
    status = df["solver_status"].astype(object).fillna("") if "solver_status" in df else pd.Series("", df.index)
    exact = [is_exact(m, int(k)) for m, k in zip(df["method"], df["k"])]
    proves = (status == "optimal") | ((status == "") & pd.Series(exact, index=df.index))
    best = df.groupby(["name", "k"])["relative"].min().to_frame()
    proven = df[proves].groupby(["name", "k"])["relative"].min()
    best["proven"] = best.index.isin(proven.index)
    best.loc[proven.index, "relative"] = proven
    source = pd.Series(np.where(status == "optimal", "MILP", "exact"), index=df.index)
    by = df[proves].assign(source=source[proves]).groupby(["name", "k"])["source"]
    best["source"] = by.agg(lambda s: "MILP" if (s == "MILP").all() else "exact")
    best["source"] = best["source"].fillna("")
    return best


def styles(variants) -> dict:
    """Colour and marker per variant, fixed by its position in ``variants.py``.

    A variant gets the same colour in every run, whatever the order of ``--method`` and
    whichever other variants ran. Names that are not in ``variants.py`` (one-off options,
    or a second copy of a name from another run) take the free colours after them.
    """
    from variants import VARIANTS

    known = list(VARIANTS)
    names = list(dict.fromkeys(variants))
    slots, used = {}, set()
    for v in names:  # fixed slot for the first variant of each known name
        base = v.split(" (")[0]  # "beam (2026-11-27...)" -> "beam"
        if base in known and known.index(base) not in used:
            slots[v] = known.index(base)
            used.add(slots[v])
    free = (i for i in range(len(known), 10 * len(COLORS)) if i not in used)
    for v in names:
        if v not in slots:
            slots[v] = next(free)
    ordered = sorted(names, key=lambda v: slots[v])
    # past len(COLORS) the colours repeat, so the marker shifts: (colour, marker) stays unique
    return {v: (COLORS[slots[v] % len(COLORS)],
                MARKERS[(slots[v] + slots[v] // len(COLORS)) % len(MARKERS)]) for v in ordered}


def _clean(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def _percent(ax) -> None:
    from matplotlib.ticker import PercentFormatter
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))  # decimals chosen from the range


def _plain_log_ticks(axis) -> None:
    """Log axis with plain numbers (20, not 2×10¹); small ticks labelled only on short ranges."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    axis.set_major_formatter(plain)
    low, high = axis.get_view_interval()
    axis.set_minor_formatter(plain if high / max(low, 1e-9) < 20 else NullFormatter())


def _label_groups(points: dict) -> list:
    """Group points that are almost on top of each other (log time, error), so that their
    labels do not overlap: [(names, (x, y)), ...]."""
    xs = np.log10([max(x, 1e-9) for x, _ in points.values()])
    ys = np.array([y for _, y in points.values()])
    span_x = max(xs.max() - xs.min(), 1e-9)
    span_y = max(ys.max() - ys.min(), 1e-9)
    groups = []
    for (name, (x, y)), lx in zip(points.items(), xs):
        for group in groups:
            gx, gy = group[2], group[1][1]
            if abs(lx - gx) / span_x < 0.06 and abs(y - gy) / span_y < 0.06:
                group[0].append(name)
                break
        else:
            groups.append([[name], (x, y), lx])
    return [(names, xy) for names, xy, _ in groups]


def _median_line(ax, data: pd.DataFrame, column: str, edges, color, marker) -> None:
    """Median of ``column`` per size range (only ranges with at least 3 samples)."""
    ranges = pd.cut(data["cells"], edges, include_lowest=True)
    per_range = data.groupby(ranges, observed=True).agg(
        x=("cells", lambda c: float(np.exp(np.log(c).mean()))), y=(column, "median"),
        n=(column, "size"))
    per_range = per_range[per_range["n"] >= 3]
    ax.plot(per_range["x"], per_range["y"], color=color, marker=marker, markersize=6,
            linewidth=2, markeredgecolor="white", markeredgewidth=1)


OPTIMUM_STYLE = {"color": TEXT, "linestyle": (0, (5, 3)), "linewidth": 1.4}


def _optimum_of(data: pd.DataFrame, k: int, best: pd.DataFrame | None) -> pd.DataFrame | None:
    """The best-known rows for the samples of ``data`` (None if nothing is proven)."""
    if best is None:
        return None
    samples = data.drop_duplicates("name").set_index("name")[["cells", "group"]]
    known = best[best.index.get_level_values("k") == k].droplevel("k")
    out = samples.join(known, how="inner")
    return out if out["proven"].any() else None


def plot_k(df: pd.DataFrame, k: int, style: dict | None = None, best: pd.DataFrame | None = None):
    """Figure with the four panels for one value of k (``best``: see ``best_known``)."""
    import matplotlib.pyplot as plt

    data = df[df["k"] == k]
    style = style or styles(df["variant"])
    variants = [v for v in style if v in set(data["variant"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    (a, b), (c, d) = axes
    edges = np.geomspace(data["cells"].min(), data["cells"].max() + 1, 9)
    optimum = _optimum_of(data, k, best)

    # (a) error vs time
    points = {}
    for v in variants:
        g = data[data["variant"] == v]
        color, marker = style[v]
        points[v] = (g["time_ms"].mean(), g["relative"].mean())
        a.scatter(*points[v], s=90, color=color, marker=marker, edgecolors="white",
                  linewidths=2, zorder=3)
    for names, (x, y) in _label_groups(points):  # nearly equal points share one label
        a.annotate(", ".join(names), (x, y), xytext=(7, 5), textcoords="offset points",
                   fontsize=8, color=TEXT)
    if optimum is not None:
        a.axhline(optimum["relative"].mean(), zorder=2, **OPTIMUM_STYLE)
    a.set_xscale("log")
    a.margins(x=0.2, y=0.15)
    _plain_log_ticks(a.xaxis)
    a.set_xlabel("mean time per sample (ms, log scale)")
    a.set_ylabel("mean relative error")
    _percent(a)
    _clean(a, "(a) error vs time · lower left is better")

    # (b) time vs size and (d) error vs size
    for ax, column in ((b, "time_ms"), (d, "relative")):
        for v in variants:
            g = data[data["variant"] == v]
            color, marker = style[v]
            ax.scatter(g["cells"], g[column], s=10, color=color, alpha=0.18, linewidths=0)
            _median_line(ax, g, column, edges, color, marker)
        ax.set_xscale("log")
        ax.set_xlabel("matrix size N·C (cells, log scale)")
    if optimum is not None:
        ranges = pd.cut(optimum["cells"], edges, include_lowest=True)
        line = optimum.groupby(ranges, observed=True).agg(
            x=("cells", lambda c: float(np.exp(np.log(c).mean()))), y=("relative", "median"),
            n=("relative", "size"))
        line = line[line["n"] >= 3]
        d.plot(line["x"], line["y"], zorder=4, **OPTIMUM_STYLE)
    b.set_yscale("log")
    for axis in (b.xaxis, b.yaxis, d.xaxis):
        _plain_log_ticks(axis)
    b.set_ylabel("time (ms, log scale)")
    _clean(b, "(b) time vs size · line = median per size range")
    d.set_ylabel("relative error")
    _percent(d)
    _clean(d, "(d) error vs size · line = median per size range")

    # (c) error per group
    groups = [g for g in GROUP_ORDER if g in set(data["group"])]
    groups += sorted(set(data["group"]) - set(groups))
    width = 0.8 / max(1, len(variants))
    x = np.arange(len(groups))
    for i, v in enumerate(variants):
        means = data[data["variant"] == v].groupby("group")["relative"].mean()
        c.bar(x + (i - (len(variants) - 1) / 2) * width, [means.get(g, np.nan) for g in groups],
              width=width * 0.9, color=style[v][0], label=v)
    if optimum is not None:
        per_group = optimum.groupby("group")["relative"].mean()
        for i, g in enumerate(groups):
            if g in per_group:
                c.hlines(per_group[g], i - 0.45, i + 0.45, zorder=3, **OPTIMUM_STYLE)
    sizes = data.drop_duplicates("name").groupby("group").size()
    c.set_xticks(x, [f"{g}\n(n={sizes.get(g, 0)})" for g in groups])
    c.set_ylabel("mean relative error")
    _percent(c)
    _clean(c, "(c) error per group of samples")
    c.grid(False, axis="x")

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=style[v][0], marker=style[v][1], linewidth=2, label=v)
               for v in variants]
    if optimum is not None:
        proven, n = int(optimum["proven"].sum()), len(optimum)
        sources = sorted(set(optimum.loc[optimum["proven"], "source"]))
        if sources == ["MILP"]:
            who = "from the MILP"
        elif sources == ["exact"]:
            who = "from an exact method"
        else:
            who = "from the MILP or an exact method"
        label = (f"optimum ({who})" if proven == n
                 else f"optimum ({who}, proven in {proven}/{n}; else best found)")
        handles.append(Line2D([], [], label=label, **OPTIMUM_STYLE))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), frameon=False,
               fontsize=9)
    title = f"k = {k} · {len(data['name'].unique())} samples"
    left_out = df.attrs.get("left_out", {}).get(k)
    if left_out is not None:
        title += f" solved by every method ({left_out} left out)"
    if df.attrs.get("subset"):
        title += f" · {df.attrs['subset']}"
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


SPLIT_FOLDERS = {True: ("optimum_proven", "only the samples with a proven optimum"),
                 False: ("optimum_unknown", "only the samples without a proven optimum")}


def split_by_optimum(df: pd.DataFrame, best: pd.DataFrame) -> dict:
    """{folder name: rows} splitting each k into the samples with and without a proven
    optimum, only for the k where both parts exist (e.g. a MILP that skipped the largest
    models). Each part keeps ``df.attrs`` plus ``attrs["subset"]`` (a title for the charts)."""
    parts = {}
    for k, data in df.groupby("k"):
        known = best[best.index.get_level_values("k") == k].droplevel("k")["proven"]
        proven = data["name"].map(known).fillna(False).astype(bool)
        if proven.all() or not proven.any():
            continue
        for flag in (True, False):
            parts.setdefault(SPLIT_FOLDERS[flag][0], []).append(data[proven == flag])
    out = {}
    for flag in (True, False):
        folder, subset = SPLIT_FOLDERS[flag]
        if folder in parts:
            frame = pd.concat(parts[folder])
            frame.attrs = {**df.attrs, "subset": subset}
            out[folder] = frame
    return out


def save_charts(df: pd.DataFrame, folder: Path, best: pd.DataFrame | None = None) -> list[Path]:
    """One PNG per k in ``folder`` (``k1.png``, ``k2.png``...); ``best``: see ``best_known``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    style = styles(df["variant"])
    paths = []
    for k in sorted(df["k"].unique()):
        fig = plot_k(df, int(k), style, best)
        path = folder / f"k{int(k)}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths
