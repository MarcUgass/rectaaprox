"""Entry point of the library: ``solve(M, k, weights=None, method="auto")``.

Checks the input and calls the chosen algorithm. Algorithms live in
``rectapprox.solvers``. Available methods (see ``METHODS``):

- ``"auto"``: the best available method for ``k`` (default);
- ``"exact"``: exact solution (only k = 1 for now).
"""

import numpy as np

from rectapprox.rectangle import Rectangle
from rectapprox.solvers.exact_k1 import exact_k1


def _exact(m, k, weights):
    if k == 1:
        return exact_k1(m, weights)
    raise NotImplementedError(f"method 'exact' is not implemented for k = {k} yet")


# name -> function(matrix, k, weights) returning a list of rectangles
METHODS = {
    "exact": _exact,
}


def default_method(k: int) -> str:
    """Method used by ``method="auto"`` for a given ``k``."""
    if k == 1:
        return "exact"
    raise NotImplementedError(f"No method is available for k = {k} yet")


def solve(matrix, k: int, weights=None, method: str = "auto") -> list[Rectangle]:
    """Approximate the 1s of ``matrix`` with at most ``k`` disjoint rectangles.

    ``matrix``: 2D array-like of 0/1 (or booleans), rows from top to bottom.
    ``k``: maximum number of rectangles (integer >= 1).
    ``weights``: optional cost of each cell (same shape, all > 0); None = all 1.
    ``method``: algorithm to use, ``"auto"`` (best available for ``k``) or a name
    in ``METHODS``.

    Returns a list of :class:`Rectangle` (Python-style bounds, so ``M[r.slices]``
    is the part covered by ``r``), minimizing the error measured by ``evaluate``.
    """
    m = np.asarray(matrix, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {m.shape}")
    if not m.any():
        raise ValueError("The matrix has no 1s: there is no module to approximate")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    name = default_method(k) if method == "auto" else method
    if name not in METHODS:
        raise ValueError(f"Unknown method {method!r}; available: 'auto', "
                         + ", ".join(repr(n) for n in METHODS))
    return METHODS[name](m, int(k), weights)
