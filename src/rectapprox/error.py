"""Error of a solution: how badly a set of rectangles approximates the module.

Error = weight of the 0-cells covered by the rectangles (excess)
      + weight of the 1-cells left uncovered (defect).

With every weight equal to 1 this is the number of misclassified cells.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from rectapprox.rectangle import Rectangle


@dataclass(frozen=True)
class ErrorReport:
    """Error of a solution, split into its two kinds."""

    total: float  # excess + defect
    excess: float  # weight of 0-cells covered (false positives)
    defect: float  # weight of 1-cells not covered (false negatives)
    relative: float  # total / module_weight (1.0 = as bad as no rectangle at all)
    module_weight: float  # total weight of the 1-cells


def _plain(value) -> float | int:
    """Python int when the value is whole (all weights 1), float otherwise."""
    value = float(value)
    return int(value) if value.is_integer() else value


def prepare_weights(m: np.ndarray, weights) -> np.ndarray:
    """Weight matrix for ``m``: all ones if ``weights`` is None, otherwise checked."""
    if weights is None:
        return np.ones(m.shape)
    a = np.asarray(weights, dtype=float)
    if a.shape != m.shape:
        raise ValueError(f"Weights have shape {a.shape}, the matrix has shape {m.shape}")
    if not np.all(a > 0):
        raise ValueError("All weights must be > 0")
    return a


def check_solution(rects: list[Rectangle], shape: tuple[int, int]) -> None:
    """Raise ``ValueError`` if a rectangle leaves the matrix or two rectangles overlap."""
    n_rows, n_cols = shape
    for r in rects:
        if not isinstance(r, Rectangle):
            raise TypeError(f"Expected Rectangle objects, got {type(r).__name__}")
        if r.r2 > n_rows or r.c2 > n_cols:
            raise ValueError(f"{r} does not fit in a {n_rows}x{n_cols} matrix")
    for a, b in combinations(rects, 2):
        if a.overlaps(b):
            raise ValueError(f"Rectangles overlap: {a} and {b}")


def evaluate(matrix, rects: list[Rectangle], weights=None) -> ErrorReport:
    """Error of approximating the 1s of ``matrix`` with ``rects``.

    ``weights`` (same shape as the matrix, all > 0) gives each cell's cost; ``None``
    means every cell weighs 1. The rectangles must fit in the matrix and must not
    overlap. An empty list is a valid solution (every 1 is left out).
    """
    m = np.asarray(matrix, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {m.shape}")
    if not m.any():
        raise ValueError("The matrix has no 1s: there is no module to approximate")
    a = prepare_weights(m, weights)
    check_solution(rects, m.shape)

    covered = np.zeros(m.shape, dtype=bool)
    for r in rects:
        covered[r.slices] = True

    excess = a[covered & ~m].sum()
    defect = a[m & ~covered].sum()
    module_weight = a[m].sum()
    return ErrorReport(
        total=_plain(excess + defect),
        excess=_plain(excess),
        defect=_plain(defect),
        relative=float((excess + defect) / module_weight),
        module_weight=_plain(module_weight),
    )
