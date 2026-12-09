"""The MILP solvers ("backends") that can solve the model of ``model.py``.

Each backend is an optional dependency, imported only when used:

- ``"highs"``: HiGHS through ``scipy.optimize.milp`` (simplex + branch and bound);
- ``"cpsat"``: Google OR-Tools CP-SAT (SAT techniques; integer coefficients only);
- ``"scip"``: SCIP through PySCIPOpt (simplex + branch and bound).

Every backend maximizes ``model.objective`` and returns a :class:`Outcome`.
"""

from dataclasses import dataclass

import numpy as np

from rectapprox.solvers.milp.model import Model

INSTALL_HINT = 'install the optional MILP solvers with: pip install -e ".[milp]"'


@dataclass(frozen=True)
class Outcome:
    """What a backend found."""

    chosen: np.ndarray       # indices of the variables (rectangles) set to 1
    status: str              # "optimal" | "time_limit" (a solution, optimum not proven) | "no_solution"
    objective_bound: float   # upper bound of the objective (= its value when optimal)


def _import(module: str, package: str):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"The MILP backend needs the package '{package}'; {INSTALL_HINT}") from error


def _matrix_csc(model: Model):
    """Sparse matrix of all the rules (cells, then "at most k") in compressed-column form."""
    sparse = _import("scipy.sparse", "scipy")
    n = model.n_variables
    rows = np.r_[model.rule, np.full(n, model.n_rules)]
    cols = np.r_[model.var, np.arange(n)]
    a = sparse.csc_array((np.ones(len(rows)), (rows, cols)), shape=(model.n_rules + 1, n))
    a.sort_indices()
    return a, np.r_[np.ones(model.n_rules), float(model.k)]


def _rule_groups(model: Model) -> list[np.ndarray]:
    """Variables of every cell rule, one array per rule."""
    order = np.argsort(model.rule, kind="stable")
    bounds = np.searchsorted(model.rule[order], np.arange(model.n_rules + 1))
    var = model.var[order]
    return [var[bounds[i]:bounds[i + 1]] for i in range(model.n_rules)]


def solve_highs(model: Model, time_limit: float | None, threads: int | None) -> Outcome:
    optimize = _import("scipy.optimize", "scipy")
    a, upper = _matrix_csc(model)
    n = model.n_variables
    options = {"disp": False}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    res = optimize.milp(-model.objective, integrality=np.ones(n),
                        bounds=optimize.Bounds(np.zeros(n), np.ones(n)),
                        constraints=optimize.LinearConstraint(a, -np.inf, upper), options=options)
    if res.x is None:
        return Outcome(np.array([], dtype=int), "no_solution", np.inf)
    chosen = np.flatnonzero(res.x > 0.5)
    if res.status == 0:
        return Outcome(chosen, "optimal", float(model.objective[chosen].sum()))
    bound = getattr(res, "mip_dual_bound", None)
    return Outcome(chosen, "time_limit", np.inf if bound is None else -float(bound))


def solve_cpsat(model: Model, time_limit: float | None, threads: int | None) -> Outcome:
    if not model.integral:
        raise ValueError("backend 'cpsat' needs integer gains (integer weights)")
    cp_model = _import("ortools.sat.python.cp_model", "ortools")
    cp = cp_model.CpModel()
    x = [cp.new_bool_var(f"x{j}") for j in range(model.n_variables)]
    for group in _rule_groups(model):
        cp.add_at_most_one([x[j] for j in group])
    cp.add(sum(x) <= model.k)
    cp.maximize(cp_model.LinearExpr.weighted_sum(x, [int(v) for v in model.objective]))
    solver = cp_model.CpSolver()
    if time_limit is not None:
        solver.parameters.max_time_in_seconds = float(time_limit)
    if threads is not None:
        solver.parameters.num_workers = int(threads)
    status = solver.solve(cp)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Outcome(np.array([], dtype=int), "no_solution", np.inf)
    chosen = np.array([j for j, v in enumerate(x) if solver.boolean_value(v)], dtype=int)
    if status == cp_model.OPTIMAL:
        return Outcome(chosen, "optimal", float(model.objective[chosen].sum()))
    return Outcome(chosen, "time_limit", float(solver.best_objective_bound))


def solve_scip(model: Model, time_limit: float | None, threads: int | None) -> Outcome:
    scip = _import("pyscipopt", "pyscipopt")
    m = scip.Model()
    m.hideOutput()
    if time_limit is not None:
        m.setParam("limits/time", float(time_limit))
    x = [m.addVar(vtype="B", obj=float(v)) for v in model.objective]
    m.setMaximize()
    for group in _rule_groups(model):
        m.addCons(scip.quicksum(x[j] for j in group) <= 1)
    m.addCons(scip.quicksum(x) <= model.k)
    m.optimize()
    if m.getNSols() == 0:
        return Outcome(np.array([], dtype=int), "no_solution", np.inf)
    sol = m.getBestSol()
    chosen = np.array([j for j, v in enumerate(x) if m.getSolVal(sol, v) > 0.5], dtype=int)
    if m.getStatus() == "optimal":
        return Outcome(chosen, "optimal", float(model.objective[chosen].sum()))
    return Outcome(chosen, "time_limit", float(m.getDualbound()))


BACKENDS = {
    "highs": solve_highs,
    "cpsat": solve_cpsat,
    "scip": solve_scip,
}
