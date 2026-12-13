"""FloorSet-Prime (Intel Labs, https://github.com/IntelLabs/FloorSet) -> samples.

FloorSet stores complete floorplans. Every block is a rectilinear polygon (integer
vertex coordinates, y axis pointing up). The conversion:

1. Pixelate the whole floorplan: a pixel of ``pixel`` x ``pixel`` units belongs to the
   block that contains its centre.
2. For every block, cut its bounding box: its pixels are 1, every other pixel
   (neighbouring blocks) is 0.
3. Keep the block if its window fits the size levels (4-50 per side) and it is a
   single piece without holes.

With ``pixel = 1`` the conversion is exact. Reading the original ``.pth`` files needs
PyTorch (optional extra ``floorset``); the rest only needs numpy.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from rectapprox import bounding_box, is_simple_module

from samplegen.config import LEVELS, level_for_size
from samplegen.io import JSON_DIR, write_index, write_sample
from rectapprox.kzero import k_zero
from samplegen.sample import FLOORSET, Sample
from samplegen.validate import validate_sample

DEFAULT_RAW = Path("data/raw/floorset/PrimeTensorDataTest")
DEFAULT_OUT = Path("samples/floorset")
MIN_SIDE = min(level.min_size for level in LEVELS.values())
MAX_SIDE = max(level.max_size for level in LEVELS.values())


# --- Reading the original files (needs PyTorch) ----------------------------------------

def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Reading FloorSet needs PyTorch. Install the CPU build with:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
        ) from exc
    return torch


def _clean_polygon(tensor) -> np.ndarray:
    """Polygon tensor -> integer (n, 2) array without padding rows nor repeated last vertex."""
    p = tensor.float().numpy()
    p = p[~(p == -1).all(axis=1)]
    if len(p) > 1 and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    return np.rint(p).astype(int)


def read_floorplans(raw_dir: Path = DEFAULT_RAW):
    """Yield ``(floorplan_id, polygons)`` for every floorplan of a FloorSet-Prime folder.

    ``raw_dir`` contains ``config_<n>/primelabel_<k>.pth`` files (n = number of blocks).
    ``floorplan_id`` is ``"n<n>_f<k>_l<layout>"``.
    """
    torch = _torch()
    raw_dir = Path(raw_dir)
    files = sorted(
        raw_dir.glob("config_*/primelabel_*.pth"),
        key=lambda p: (int(p.parent.name.split("_")[1]), int(p.stem.split("_")[1])),
    )
    if not files:
        raise FileNotFoundError(f"No config_*/primelabel_*.pth files in {raw_dir}")
    for path in files:
        n_blocks = path.parent.name.split("_")[1]
        file_id = path.stem.split("_")[1]
        for layout, (_metrics, polygons) in enumerate(torch.load(path, weights_only=True)):
            yield f"n{n_blocks}_f{file_id}_l{layout}", [_clean_polygon(p) for p in polygons]


# --- Polygons -> matrices (numpy only) ---------------------------------------------------

def _inside(polygon: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Points strictly classified inside a rectilinear polygon (ray casting to the right).

    Half-open rule: points exactly on an edge are assigned consistently, so in a
    tiling every point belongs to exactly one block.
    """
    inside = np.zeros(xs.shape, dtype=bool)
    nxt = np.roll(polygon, -1, axis=0)
    for (x1, y1), (x2, y2) in zip(polygon, nxt):
        if x1 == x2 and y1 != y2:  # only vertical edges can cross a horizontal ray
            lo, hi = min(y1, y2), max(y1, y2)
            inside ^= (ys >= lo) & (ys < hi) & (xs < x1)
    return inside


def rasterize(polygons: list[np.ndarray], pixel: int = 1) -> np.ndarray:
    """Block index of every pixel of the floorplan (-1 = no block). Row 0 is the top."""
    width = max(int(p[:, 0].max()) for p in polygons)
    height = max(int(p[:, 1].max()) for p in polygons)
    n_cols, n_rows = -(-width // pixel), -(-height // pixel)  # ceil
    labels = np.full((n_rows, n_cols), -1, dtype=int)
    for b, poly in enumerate(polygons):
        # only test the pixels inside the polygon's bounding box
        c1, c2 = int(poly[:, 0].min()) // pixel, -(-int(poly[:, 0].max()) // pixel)
        r1, r2 = int(poly[:, 1].min()) // pixel, -(-int(poly[:, 1].max()) // pixel)
        xs = (np.arange(c1, c2) + 0.5) * pixel
        ys = (np.arange(r1, r2) + 0.5) * pixel
        gx, gy = np.meshgrid(xs, ys)
        inside = _inside(poly, gx, gy)
        block_rows = labels[r1:r2, c1:c2]  # y grows with the row index here
        block_rows[inside] = b
    return np.flipud(labels)  # y axis up -> row 0 at the top


def block_samples(floorplan_id: str, polygons: list[np.ndarray], pixel: int = 1):
    """Samples of one floorplan, plus the reasons why other blocks were skipped."""
    labels = rasterize(polygons, pixel)
    samples, skipped = [], Counter()
    for b, poly in enumerate(polygons):
        mask = labels == b
        if not mask.any():
            skipped["vanished at this resolution"] += 1
            continue
        m = np.ascontiguousarray(mask[bounding_box(mask).slices])
        if min(m.shape) < MIN_SIDE or max(m.shape) > MAX_SIDE:
            skipped[f"window outside {MIN_SIDE}-{MAX_SIDE}"] += 1
            continue
        if not is_simple_module(m):
            skipped["not a single piece without holes"] += 1
            continue
        samples.append(Sample(
            name=f"floorset_{floorplan_id}_b{b:03d}_p{pixel}",
            source=FLOORSET,
            shape="block",
            level=level_for_size(max(m.shape)),
            n_rows=m.shape[0],
            n_cols=m.shape[1],
            weight_mode="uniform",
            seed=None,
            k_zero=k_zero(m),
            M=m,
            A=None,
            meta={
                "dataset": "FloorSet-Prime",
                "floorplan": floorplan_id,
                "block": b,
                "pixel": pixel,
                "polygon": poly.tolist(),  # original vertices (x, y), y axis up
            },
        ))
    return samples, skipped


def convert(raw_dir: Path = DEFAULT_RAW, out: Path = DEFAULT_OUT, pixel: int = 1,
            clean: bool = False) -> tuple[list[Sample], Counter]:
    """Convert every floorplan of ``raw_dir`` and write the samples to ``out``."""
    out = Path(out)
    if clean and (out / JSON_DIR).exists():
        for old in (out / JSON_DIR).glob("*.json"):
            old.unlink()
    samples, skipped = [], Counter()
    for floorplan_id, polygons in read_floorplans(raw_dir):
        found, why = block_samples(floorplan_id, polygons, pixel)
        samples += found
        skipped += why
    for s in samples:
        validate_sample(s)
        write_sample(s, out)
    write_index(out)
    return samples, skipped
