"""Checks every sample must pass (samples/synthetic/README.md, sections 1 and 3).

Common to every source: valid matrix and weights, one piece, no holes, correct k_zero.
Then each source has its own rules:
- synthetic: touches the 4 borders, name format, size inside its level, realism
  limits, has some 0 (except rectangles) and the k_zero its shape promises;
- reference: nothing else (hand-made examples may have a margin of 0s);
- external datasets (floorset, ...): touches the 4 borders and size inside its level.
"""

import numpy as np

from rectapprox import has_holes, is_connected, touches_all_borders

from samplegen.config import LEVELS, level_for_size
from rectapprox.kzero import k_zero
from samplegen.sample import REFERENCE, SYNTHETIC, Sample
from samplegen.shapes import expected_k_zero, realism_problems


def expected_name(sample: Sample) -> str:
    """Name format of synthetic samples."""
    return (
        f"{sample.shape}_{sample.n_rows}x{sample.n_cols}"
        f"_{sample.weight_mode}_s{sample.seed}"
    )


def problems(sample: Sample) -> list[str]:
    """List of broken rules (empty if the sample is valid)."""
    found = []
    m = sample.M
    if m.dtype != bool:
        found.append("M must only contain 0 and 1")
    if m.shape != (sample.n_rows, sample.n_cols):
        found.append(f"M has shape {m.shape}, expected {(sample.n_rows, sample.n_cols)}")
    if sample.A is not None:
        if sample.A.shape != m.shape:
            found.append("A must have the same shape as M")
        elif not np.all(sample.A > 0):
            found.append("All weights in A must be > 0")
    if not is_connected(m):
        found.append("The 1s are not a single piece")
    if has_holes(m):
        found.append("The shape has holes")
    if found:  # the remaining checks need a valid single piece
        return found

    computed = k_zero(m)
    if computed != sample.k_zero:
        found.append(f"k_zero is {computed}, sample says {sample.k_zero}")

    if sample.source == REFERENCE:
        return found
    if not touches_all_borders(m):
        found.append("The shape does not touch the 4 borders")

    if sample.source == SYNTHETIC:
        if sample.name != expected_name(sample):
            found.append(f"Name should be {expected_name(sample)!r}")
        found += realism_problems(sample.shape, m)
        level = LEVELS[sample.level]
        if not all(level.min_size <= n <= level.max_size for n in m.shape):
            found.append(f"Size {m.shape} outside level {sample.level!r}")
        if m.all() and sample.shape not in ("rect", "kzero1"):
            found.append("The shape has no 0s")
        expected = expected_k_zero(sample.shape)
        if expected is not None and computed != expected:
            found.append(f"k_zero is {computed}, {sample.shape} needs {expected}")
    else:  # external dataset: the level follows the longest side
        if min(m.shape) < min(lv.min_size for lv in LEVELS.values()):
            found.append(f"Size {m.shape} too small for any level")
        if sample.level != level_for_size(max(m.shape)):
            found.append(f"Level should be {level_for_size(max(m.shape))!r}")
    return found


def validate_sample(sample: Sample) -> None:
    """Raise ``ValueError`` listing every broken rule."""
    found = problems(sample)
    if found:
        raise ValueError(f"Invalid sample {sample.name}: " + "; ".join(found))
