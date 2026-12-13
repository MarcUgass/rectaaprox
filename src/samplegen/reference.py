"""Reference samples: hand-made examples that are not generated (samples/synthetic/README.md, section 6)."""

import numpy as np

from rectapprox.kzero import k_zero
from samplegen.sample import REFERENCE, Sample

# Staircase module with a margin of 0s (5 steps, k_zero = 5), rows from top to bottom.
REFERENCE_STAIRS_ROWS = (
    ".........",
    ".#####...",
    ".#####...",
    ".#####...",
    ".####....",
    ".###.....",
    ".##......",
    ".#.......",
    ".........",
)


def reference_stairs() -> Sample:
    m = np.array([[ch == "#" for ch in row] for row in REFERENCE_STAIRS_ROWS])
    return Sample(
        name="reference_stairs",
        source=REFERENCE,
        shape="reference",
        level="small",
        n_rows=m.shape[0],
        n_cols=m.shape[1],
        weight_mode="uniform",
        seed=None,
        k_zero=k_zero(m),
        M=m,
        A=None,
    )


REFERENCE_SAMPLES = (reference_stairs,)
