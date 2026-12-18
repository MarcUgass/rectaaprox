"""``method="guillotine"``: one method for every k, built on straight (guillotine) cuts.

- k = 1: ``kadane_k1``;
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
from rectapprox.solvers.guillotine.k1 import kadane_k1
from rectapprox.solvers.guillotine.k2 import exact_k2
from rectapprox.solvers.guillotine.k3 import exact_k3

EXACT_UP_TO = 3  # the solution is optimal for k <= EXACT_UP_TO


def guillotine(matrix, k: int, weights=None, compress: bool = True) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles: optimal for k <= 3, best guillotine for k >= 4.

    ``compress`` (default True): solve the matrix with identical consecutive rows and
    columns merged (same optimum; for now only without weights or with all weights equal).
    """
    if compress:
        return solve_compressed(guillotine, matrix, k, weights, compress=False)
    if k == 1:
        return kadane_k1(matrix, weights)
    if k == 2:
        return exact_k2(matrix, weights)
    if k == 3:
        return exact_k3(matrix, weights)
    return guillotine_table(matrix, k, weights, compress=False)
