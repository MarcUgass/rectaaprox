"""The 0/1 model behind the MILP method (solver independent, numpy only).

One variable per rectangle with a positive gain (a rectangle with gain <= 0 never helps):

    maximize   sum_j gain_j * x_j
    subject to sum_{j covers cell} x_j <= 1     for every cell   (rectangles do not overlap)
               sum_j x_j <= k                                    (at most k rectangles)
               x_j in {0, 1}

Only cells covered by two or more rectangles get a rule: with x_j <= 1 already a bound of
every variable, a cell covered by one rectangle limits nothing.

Option ``reduce``: keep only the rectangles whose four border strips (first row, last row,
first column, last column) all have a positive gain. If a border strip has gain <= 0,
cutting it off gives a smaller rectangle with at least the same gain and no new overlap,
so replacing it (and repeating) turns any optimal solution into one that only uses kept
rectangles, with the same number of them: the optimum does not change. On the synthetic
samples about 25-55 % of the variables remain.

Ties: when every gain is an integer (weights 1, or the merged cells of a compressed
matrix), the objective is ``(k + 1) * gain_j - 1`` per rectangle instead of ``gain_j``.
The penalty of at most k rectangles adds up to less than one unit of gain, so the optimal
total gain does not change, and among the solutions with that gain the one with the fewest
rectangles wins (as in the other methods). Integer coefficients are also what CP-SAT needs.
"""

from dataclasses import dataclass

import numpy as np

from rectapprox.error import prepare_weights


class ModelTooLarge(ValueError):
    """The model would have more variables than ``max_variables``."""

    def __init__(self, n_variables: int, max_variables: int):
        super().__init__(f"the model would have {n_variables} variables (max_variables={max_variables})")
        self.n_variables = n_variables


@dataclass(frozen=True)
class Model:
    """A 0/1 model ready for any backend."""

    rects: np.ndarray        # (n, 4) int: r1, r2, c1, c2 of each variable (Python-style bounds)
    gains: np.ndarray        # (n,) gain of each rectangle
    objective: np.ndarray    # (n,) coefficient maximized by the backend (see "Ties" above)
    integral: bool           # True if every gain is an integer (objective = (k+1)*gain - 1)
    rule: np.ndarray         # (nnz,) rule (constraint) of each nonzero: 0 .. n_rules - 1
    var: np.ndarray          # (nnz,) variable of each nonzero (all coefficients are 1)
    n_rules: int             # number of "at most one per cell" rules (the "at most k" one is apart)
    k: int
    module_weight: float     # total weight of the 1s (error = module_weight - total gain)

    @property
    def n_variables(self) -> int:
        return len(self.gains)

    def gain_bound(self, objective_bound: float) -> float:
        """Upper bound of the total gain from an upper bound of the objective."""
        if not self.integral:
            return float(objective_bound)
        # (k+1)*G - n <= B with n <= k rectangles, and G is an integer
        return float(np.floor((objective_bound + self.k) / (self.k + 1) + 1e-9))


def _strip_gain(table, r1, r2, c1, c2):
    return table[r2, c2] - table[r1, c2] - table[r2, c1] + table[r1, c1]


def build_model(matrix, k: int, weights=None, reduce: bool = False,
                max_variables: int | None = None) -> Model:
    """Variables (rectangles with gain > 0) and rules of the 0/1 model of ``matrix``.

    ``reduce``: drop the rectangles with a border strip that does not add gain (same optimum).
    ``max_variables``: raise :class:`ModelTooLarge` (before building the rules, which take
    most of the memory) if there would be more variables than this; None = no limit.
    """
    m = np.asarray(matrix, dtype=bool)
    a = prepare_weights(m, weights)
    n_rows, n_cols = m.shape
    table = np.zeros((n_rows + 1, n_cols + 1))
    table[1:, 1:] = np.where(m, a, -a).cumsum(axis=0).cumsum(axis=1)

    # every rectangle at once: bands of rows x bands of columns
    r1, r2 = np.triu_indices(n_rows + 1, k=1)
    c1, c2 = np.triu_indices(n_cols + 1, k=1)
    gain = (table[r2][:, c2] - table[r1][:, c2] - table[r2][:, c1] + table[r1][:, c1])
    band, cols = np.nonzero(gain > 1e-9)
    gains = gain[band, cols]
    rects = np.stack([r1[band], r2[band], c1[cols], c2[cols]], axis=1).astype(np.int64)
    if reduce:
        a1, a2, b1, b2 = rects.T
        keep = ((_strip_gain(table, a1, a1 + 1, b1, b2) > 1e-9)       # first row
                & (_strip_gain(table, a2 - 1, a2, b1, b2) > 1e-9)     # last row
                & (_strip_gain(table, a1, a2, b1, b1 + 1) > 1e-9)     # first column
                & (_strip_gain(table, a1, a2, b2 - 1, b2) > 1e-9))    # last column
        rects, gains = rects[keep], gains[keep]
    if max_variables is not None and len(gains) > max_variables:
        raise ModelTooLarge(len(gains), max_variables)

    # the cells of every rectangle, without a Python loop: rectangle j has h*w cells,
    # its t-th cell is (r1 + t // w, c1 + t % w)
    h, w = rects[:, 1] - rects[:, 0], rects[:, 3] - rects[:, 2]
    area = h * w
    var = np.repeat(np.arange(len(gains)), area)
    t = np.arange(area.sum()) - np.repeat(np.cumsum(area) - area, area)
    cell = (rects[var, 0] + t // w[var]) * n_cols + rects[var, 2] + t % w[var]

    # one rule per cell covered by two or more rectangles
    count = np.bincount(cell, minlength=m.size)
    shared = count >= 2
    rule_of_cell = np.cumsum(shared) - 1
    keep = shared[cell]

    integral = bool(np.allclose(gains, np.round(gains)))
    objective = (k + 1) * np.round(gains) - 1 if integral else gains.copy()
    return Model(rects=rects, gains=gains, objective=objective, integral=integral,
                 rule=rule_of_cell[cell[keep]], var=var[keep], n_rules=int(shared.sum()),
                 k=int(k), module_weight=float(a[m].sum()))
