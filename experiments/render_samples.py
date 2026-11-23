"""Render overview sheets of the samples (PNG) so they can be reviewed visually.

Usage (from the project root):

    .venv/bin/python experiments/render_samples.py                            # synthetic
    .venv/bin/python experiments/render_samples.py --samples samples/floorset # a source
    .venv/bin/python experiments/render_samples.py --level small              # some levels

Output in ``<samples>/png/<level>/``:
- sources with seeds (synthetic): ``overview_s<seed>.png``, one sheet per seed with
  every shape of that level;
- sources without seeds (external datasets): ``overview.png``, up to 48 samples of the
  level spread over every k_zero.

In the synthetic set, staircase shapes (cut, cutnotch) have more seeds,
so the last sheets only contain them. Reference samples
(``reference_stairs``) are added to the first seed's sheet of their level.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window: only write files
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from samplegen.generate import shapes_for_level
from samplegen.io import load_samples, read_index

MODULE_COLOR = "#a9c8ec"  # light blue
EMPTY_COLOR = "#ffffff"
GRID_COLOR = "#7a7a7a"
CMAP = ListedColormap([EMPTY_COLOR, MODULE_COLOR])
SHEET_SIZE = 48  # samples per sheet for sources without seeds


def draw(ax, sample, title: str) -> None:
    """Draw one sample on ``ax``: module cells in blue, grid lines between cells."""
    n_rows, n_cols = sample.M.shape
    ax.imshow(sample.M, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([c - 0.5 for c in range(n_cols + 1)], minor=True)
    ax.set_yticks([r - 0.5 for r in range(n_rows + 1)], minor=True)
    ax.grid(which="minor", color=GRID_COLOR, linewidth=0.5 if max(n_rows, n_cols) < 30 else 0.2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


def render_overview(samples, title: str, path: Path, columns: int = 8) -> None:
    rows = math.ceil(len(samples) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.2, rows * 2.4), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, s in zip(axes.flat, samples):
        ax.axis("on")
        label = s.shape if s.seed is not None else (s.name if s.source == "reference" else s.meta.get("floorplan", s.name))
        draw(ax, s, f"{label}\n{s.n_rows}×{s.n_cols} · k0={s.k_zero}")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Render overview sheets of the samples.")
    parser.add_argument("--samples", type=Path, default=Path("samples/synthetic"),
                        help="folder of one source (default: samples/synthetic)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: SAMPLES/png)")
    parser.add_argument("--level", nargs="+", help="only these levels")
    args = parser.parse_args(argv)
    out = args.out or args.samples / "png"

    levels = args.level or sorted({row["level"] for row in read_index(args.samples)})
    written = 0
    for level in levels:
        samples = load_samples(args.samples, level=level)
        order = {shape: i for i, shape in enumerate(shapes_for_level(level))}
        references = [s for s in samples if s.seed is None]
        seeds = sorted({s.seed for s in samples if s.seed is not None})
        if not seeds:  # external dataset: one sheet with a spread of samples
            pick = sorted(samples, key=lambda s: (s.k_zero, s.name))
            if len(pick) > SHEET_SIZE:
                step = len(pick) / SHEET_SIZE
                pick = [pick[int(i * step)] for i in range(SHEET_SIZE)]
            render_overview(pick, f"{args.samples.name} · nivel {level} · "
                            f"{len(pick)} de {len(samples)}", out / level / "overview.png")
            written += 1
            continue
        for seed in seeds:
            sheet = [s for s in samples if s.seed == seed]
            sheet.sort(key=lambda s: order.get(s.shape, len(order)))
            if seed == seeds[0]:
                sheet += references
            render_overview(sheet, f"Nivel {level} · semilla {seed}",
                            out / level / f"overview_s{seed}.png")
            written += 1
    print(f"{written} overview sheets written to {out}")


if __name__ == "__main__":
    main()
