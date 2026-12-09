"""MILP method: the exact optimum for any k (if the solver finishes in time).

``milp(M, k)`` returns the rectangles, like every method; ``milp_result(M, k)`` also says
whether the optimum was proven, the best bound and the size of the model (used by the
benchmark). See README.md in this folder.
"""

import time
from dataclasses import dataclass

import numpy as np

from rectapprox.compress import compress as compress_matrix
from rectapprox.rectangle import Rectangle
from rectapprox.solvers.milp.backends import BACKENDS
from rectapprox.solvers.milp.model import ModelTooLarge, build_model

DEFAULT_BACKEND = "highs"


@dataclass(frozen=True)
class MilpResult:
    """Solution of the MILP and how sure it is."""

    rects: list[Rectangle]   # in the original matrix
    status: str              # "optimal" | "time_limit" | "no_solution" | "too_large"
    gain: float              # total gain of ``rects``
    gain_bound: float        # no solution can have more gain (= gain when optimal)
    module_weight: float     # error = module_weight - gain
    n_variables: int
    n_rules: int
    time_build: float        # seconds to build the model
    time_solve: float        # seconds in the backend

    @property
    def error(self) -> float:
        return self.module_weight - self.gain

    @property
    def error_bound(self) -> float:
        """No solution can have less error than this (lower bound)."""
        return self.module_weight - self.gain_bound


def milp_result(matrix, k: int, weights=None, backend: str = DEFAULT_BACKEND,
                time_limit: float | None = 60.0, threads: int | None = None,
                compress: bool = True, reduce: bool = False,
                max_variables: int | None = None) -> MilpResult:
    """Solve the 0/1 model of ``matrix`` with a MILP backend and report the details.

    ``backend``: "highs" (scipy), "cpsat" (OR-Tools) or "scip" (PySCIPOpt).
    ``time_limit``: seconds for the backend (None = no limit); when it runs out the best
    solution found is returned with ``status="time_limit"``.
    ``threads``: CPU threads of the backend (None = its default; only used by cpsat).
    ``compress`` (default True): solve the matrix with identical consecutive rows and
    columns merged (same optimum, far fewer variables).
    ``reduce`` (default False): drop the rectangles with a border that does not add gain
    (same optimum, fewer variables).
    ``max_variables`` (default None = no limit): if the model would be larger, nothing is
    solved and ``status="too_large"`` (no rectangles).
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {tuple(BACKENDS)}, got {backend!r}")
    small = compress_matrix(matrix, weights) if compress else None
    m, w = (small.matrix, small.weights) if compress else (matrix, weights)

    start = time.perf_counter()
    try:
        model = build_model(m, k, w, reduce=reduce, max_variables=max_variables)
    except ModelTooLarge as error:
        weight = float(np.asarray(m, dtype=bool).sum() if w is None
                       else np.asarray(w, dtype=float)[np.asarray(m, dtype=bool)].sum())
        return MilpResult(rects=[], status="too_large", gain=0.0, gain_bound=weight,
                          module_weight=weight, n_variables=error.n_variables, n_rules=0,
                          time_build=time.perf_counter() - start, time_solve=0.0)
    built = time.perf_counter()
    outcome = BACKENDS[backend](model, time_limit, threads)
    solved = time.perf_counter()

    rects = [Rectangle(*map(int, model.rects[j])) for j in outcome.chosen]
    if compress:
        rects = small.expand(rects)
    gain = float(model.gains[outcome.chosen].sum())
    bound = gain if outcome.status == "optimal" else model.gain_bound(outcome.objective_bound)
    # a solver stopped early may report a useless bound; the gain can never exceed the
    # weight of the module (every 1 covered, no 0 covered)
    bound = min(max(bound, gain), model.module_weight)
    return MilpResult(rects=rects, status=outcome.status, gain=gain, gain_bound=bound,
                      module_weight=model.module_weight, n_variables=model.n_variables,
                      n_rules=model.n_rules, time_build=built - start, time_solve=solved - built)


def milp(matrix, k: int, weights=None, **options) -> list[Rectangle]:
    """At most ``k`` disjoint rectangles with the maximum total gain (see ``milp_result``).

    Raises :class:`ModelTooLarge` if the model exceeds ``max_variables``.
    """
    result = milp_result(matrix, k, weights, **options)
    if result.status == "too_large":
        raise ModelTooLarge(result.n_variables, options["max_variables"])
    return result.rects
