"""Entry point of the library: ``solve(M, k, weights=None, method="auto")``.

Checks the input and calls the chosen algorithm. Algorithms live in
``rectapprox.solvers``. Available methods (see ``METHODS``):

- ``"auto"``: the best available method for ``k`` (default);
- ``"exact"``: exact solution (k = 1, 2 and 3; option ``k1_algorithm`` =
  "kadane" (default) | "brute" chooses how k = 1 is solved, both exact; option
  ``compress`` (default True) first merges identical consecutive rows and columns, see
  ``rectapprox.compress``: same optimum, smaller matrix);
- ``"beam"``: beam search heuristic for any k (options: ``beam_width``, ``score`` =
  "optimistic" | "gain", ``compress`` default True);
- ``"milp"``: exact for any k with a MILP solver, if it finishes in time (options:
  ``backend`` = "highs" | "cpsat" | "scip", ``time_limit`` (s), ``threads``,
  ``compress`` default True, ``reduce``, ``max_variables``). The solvers are optional dependencies:
  ``pip install -e ".[milp]"``.
"""

import numpy as np

from rectapprox.compress import solve_compressed
from rectapprox.rectangle import Rectangle
from rectapprox.solvers.beam import beam_search
from rectapprox.solvers.exact import exact_k1, exact_k2, exact_k3, kadane_k1
from rectapprox.solvers.milp import milp


K1_ALGORITHMS = ("brute", "kadane")


def _exact(m, k, weights, k1_algorithm: str = "kadane", compress: bool = True):
    """Exact solvers.

    ``k1_algorithm``: how k = 1 is solved (both exact; unused for k >= 2).
    ``compress`` (default True): solve the matrix with identical consecutive rows and
    columns merged (same optimum; for now only without weights or with all weights equal).
    """
    if k1_algorithm not in K1_ALGORITHMS:
        raise ValueError(f"k1_algorithm must be one of {K1_ALGORITHMS}, got {k1_algorithm!r}")
    if compress:
        return solve_compressed(_exact, m, k, weights, k1_algorithm=k1_algorithm, compress=False)
    if k == 1:
        return exact_k1(m, weights) if k1_algorithm == "brute" else kadane_k1(m, weights)
    if k == 2:
        return exact_k2(m, weights)
    if k == 3:
        return exact_k3(m, weights)
    raise NotImplementedError(f"method 'exact' is not implemented for k = {k} yet")


# name -> function(matrix, k, weights, **options) returning a list of rectangles
METHODS = {
    "exact": _exact,
    "beam": beam_search,
    "milp": milp,
}


def default_method(k: int) -> str:
    """Method used by ``method="auto"`` for a given ``k``."""
    if k in (1, 2, 3):
        return "exact"
    raise NotImplementedError(f"No method is available for k = {k} yet")


def solve(matrix, k: int, weights=None, method: str = "auto", **options) -> list[Rectangle]:
    """Approximate the 1s of ``matrix`` with at most ``k`` disjoint rectangles.

    ``matrix``: 2D array-like of 0/1 (or booleans), rows from top to bottom.
    ``k``: maximum number of rectangles (integer >= 1).
    ``weights``: optional cost of each cell (same shape, all > 0); None = all 1.
    ``method``: algorithm to use, ``"auto"`` (best available for ``k``) or a name
    in ``METHODS``.
    ``options``: extra settings of the chosen method, e.g.
    ``solve(M, 3, method="beam", beam_width=20)``.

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
    return METHODS[name](m, int(k), weights, **options)
