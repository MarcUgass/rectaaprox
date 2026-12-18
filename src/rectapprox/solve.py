"""Entry point of the library: ``solve(M, k=None, weights=None, method="auto", max_k=4)``.

Checks the input, chooses ``k`` if it is not given and calls the chosen algorithm.
Algorithms live in ``rectapprox.solvers``. Available methods (see ``METHODS``):

- ``"auto"``: the default method, today ``"strips"`` for every k;
- ``"guillotine"``: straight cuts, for any k: exact for k = 1, 2, 3 (fast dedicated
  solvers) and, from k = 4, the best solution that straight cuts can separate (it can miss
  "pinwheel" solutions);
- ``"chords"``: cut the shape along chords into its fewest rectangles (error 0 when
  k >= k_zero), then drop a piece or merge two, whichever loses the least gain, down to k;
- ``"strips"``: the best strip of every row (or column), then join neighbours down to k:
  the fastest one;
- ``"milp"``: exact for any k with a MILP solver, if it finishes in time (options:
  ``backend`` = "highs" | "cpsat" | "scip", ``time_limit`` (s), ``threads``,
  ``reduce``, ``max_variables``). The solvers are optional dependencies:
  ``pip install -e ".[milp]"``.

Every method has the option ``compress`` (default True): it first merges identical
consecutive rows and columns (``rectapprox.compress``): same optimum, smaller matrix.
"""

import numpy as np

from rectapprox.kzero import k_zero
from rectapprox.rectangle import Rectangle
from rectapprox.solvers.chords import chords
from rectapprox.solvers.guillotine import guillotine
from rectapprox.solvers.milp import milp
from rectapprox.solvers.strips import strips


DEFAULT_MAX_K = 4


# name -> function(matrix, k, weights, **options) returning a list of rectangles
METHODS = {
    "guillotine": guillotine,
    "chords": chords,
    "strips": strips,
    "milp": milp,
}


def default_method(k: int) -> str:
    """Method used by ``method="auto"`` for a given ``k`` (today ``"strips"`` for every k)."""
    return "strips"


def _check_k(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


def choose_k(matrix, max_k: int = DEFAULT_MAX_K) -> int:
    """Number of rectangles used when ``k`` is not given: ``min(k_zero, max_k)``.

    ``k_zero`` is the fewest disjoint rectangles that cover the 1s exactly (error 0).
    If it cannot be computed (several pieces, holes, or pieces touching only at a
    corner), the shape is treated as complex and ``max_k`` is returned.
    """
    max_k = _check_k(max_k, "max_k")
    try:
        return min(k_zero(matrix), max_k)
    except ValueError:
        return max_k


def solve(matrix, k: int | None = None, weights=None, method: str = "auto",
          max_k: int = DEFAULT_MAX_K, **options) -> list[Rectangle]:
    """Approximate the 1s of ``matrix`` with at most ``k`` disjoint rectangles.

    ``matrix``: 2D array-like of 0/1 (or booleans), rows from top to bottom.
    ``k``: maximum number of rectangles (integer >= 1). ``None`` (default): chosen
    from the shape with :func:`choose_k`, i.e. as many as needed for error 0 but at
    most ``max_k``.
    ``weights``: optional cost of each cell (same shape, all > 0); None = all 1.
    ``method``: algorithm to use, ``"auto"`` (default method) or a name in ``METHODS``.
    ``max_k``: upper limit for ``k`` when it is not given (ignored otherwise).
    ``options``: extra settings of the chosen method, e.g.
    ``solve(M, 6, method="milp", time_limit=1)``.

    Returns a list of :class:`Rectangle` (Python-style bounds, so ``M[r.slices]``
    is the part covered by ``r``), minimizing the error measured by ``evaluate``.
    The number of rectangles used is ``len(result)``.
    """
    m = np.asarray(matrix, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {m.shape}")
    if not m.any():
        raise ValueError("The matrix has no 1s: there is no module to approximate")
    k = choose_k(m, max_k) if k is None else _check_k(k, "k")

    name = default_method(k) if method == "auto" else method
    if name not in METHODS:
        raise ValueError(f"Unknown method {method!r}; available: 'auto', "
                         + ", ".join(repr(n) for n in METHODS))
    return METHODS[name](m, int(k), weights, **options)
