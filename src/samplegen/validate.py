"""Checks every sample must pass: valid matrix and weights, one piece, no holes, correct k_zero."""

import numpy as np

from rectapprox import has_holes, is_connected
from rectapprox.kzero import k_zero
from samplegen.sample import Sample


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
    if found:  # k_zero needs a valid single piece
        return found
    computed = k_zero(m)
    if computed != sample.k_zero:
        found.append(f"k_zero is {computed}, sample says {sample.k_zero}")
    return found


def validate_sample(sample: Sample) -> None:
    """Raise ``ValueError`` listing every broken rule."""
    found = problems(sample)
    if found:
        raise ValueError(f"Invalid sample {sample.name}: " + "; ".join(found))
