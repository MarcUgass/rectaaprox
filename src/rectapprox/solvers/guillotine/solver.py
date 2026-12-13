"""``method="guillotine"``: one method for every k, built on straight (guillotine) cuts.

- k = 1: ``kadane_k1`` (or ``exact_k1`` with ``k1_algorithm="brute"``);
- k = 2: ``exact_k2`` (one cut);
- k = 3: ``exact_k3`` (two levels of cuts);
- k >= 4: ``guillotine_table`` (table over every region).

The first three are exact and faster than the table on large matrices; the table gives the
same result for k <= 3 and, from k = 4 on, the best solution that straight cuts can
separate (it can miss "pinwheel" solutions).
"""

from rectapprox.compress import solve_compressed
from rectapprox.rectangle import Rectangle
from rectapprox.solvers.guillotine.dp import guillotine_table
from rectapprox.solvers.guillotine.k1 import exact_k1, kadane_k1
from rectapprox.solvers.guillotine.k2 import exact_k2
from rectapprox.solvers.guillotine.k3 import exact_k3

K1_ALGORITHMS = ("brute", "kadane")
EXACT_UP_TO = 3  # the solution is optimal for k <= EXACT_UP_TO


def guillotine(matrix, k: int, weights=None, k1_algorithm: str = "kadane",
               compress: bool = True) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles: optimal for k <= 3, best guillotine for k >= 4.

    ``k1_algorithm``: how k = 1 is solved, "kadane" (default) or "brute" (both exact;
    unused for k >= 2).
    ``compress`` (default True): solve the matrix with identical consecutive rows and
    columns merged (same optimum; for now only without weights or with all weights equal).
    """
    if k1_algorithm not in K1_ALGORITHMS:
        raise ValueError(f"k1_algorithm must be one of {K1_ALGORITHMS}, got {k1_algorithm!r}")
    if compress:
        return solve_compressed(guillotine, matrix, k, weights, k1_algorithm=k1_algorithm,
                                compress=False)
    if k == 1:
        return exact_k1(matrix, weights) if k1_algorithm == "brute" else kadane_k1(matrix, weights)
    if k == 2:
        return exact_k2(matrix, weights)
    if k == 3:
        return exact_k3(matrix, weights)
    return guillotine_table(matrix, k, weights, compress=False)


def exact(matrix, k: int, weights=None, k1_algorithm: str = "kadane",
          compress: bool = True) -> list[Rectangle]:
    """``method="exact"``: the same as ``guillotine`` but only where it is optimal (k <= 3)."""
    if k > EXACT_UP_TO:
        raise NotImplementedError(f"method 'exact' is only optimal up to k = {EXACT_UP_TO}; "
                                  f"use method='guillotine' (best guillotine solution) or 'milp'")
    return guillotine(matrix, k, weights, k1_algorithm=k1_algorithm, compress=compress)
