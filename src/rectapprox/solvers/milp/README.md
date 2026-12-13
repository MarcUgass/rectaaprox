# MILP (`method="milp"`)

The **exact optimum for any `k`**, found by a MILP (mixed-integer linear programming)
solver, as long as it finishes within the time limit. It is slow on large matrices, so it
is meant as a **reference** to measure how far the fast methods (`strips`, `beam`, `chords`,
`guillotine`) are from the optimum when `k ≥ 4`, where none of them guarantees it.

```python
from rectapprox import solve
from rectapprox.solvers.milp import milp_result

rects = solve(M, 4, method="milp")                         # HiGHS, 60 s, compressed
rects = solve(M, 4, method="milp", backend="cpsat", time_limit=10)

result = milp_result(M, 4)          # the same, with the details:
result.status                       # "optimal" | "time_limit" | "no_solution" | "too_large"
result.error, result.error_bound    # error found, and no solution can have less than error_bound
```

## The model

One 0/1 variable per rectangle with a **positive gain** (a rectangle with gain ≤ 0 never
helps):

```
maximize    Σ gain_j · x_j
subject to  Σ x_j over the rectangles covering a cell  ≤ 1    (for every cell: no overlaps)
            Σ x_j                                       ≤ k    (at most k rectangles)
            x_j ∈ {0, 1}
```

- Only cells covered by **two or more** rectangles get a rule: a cell covered by one
  rectangle limits nothing (`x_j ≤ 1` is already a bound).
- **Ties:** when every gain is an integer (weights 1, or a compressed matrix), each
  rectangle gets `(k + 1)·gain − 1` instead of `gain`. Together the penalties are worth less
  than one unit of gain, so the optimum is the same, and among the optimal solutions the
  one with the **fewest rectangles** wins, as in the other methods.
- The model is built with numpy (`model.py`, no loop over rectangles) and is the same for
  every backend.
- **Option `reduce`:** keep only the rectangles whose four border strips (first and last
  row, first and last column) all add gain. If a border strip has gain ≤ 0, cutting it off
  gives a smaller rectangle with at least the same gain and no new overlap, so the optimum
  (and the number of rectangles) does not change. About 25–55 % of the variables remain.

## Backends

The solvers are **optional dependencies**, imported only when used, so the library still
needs only numpy. Install them with `pip install -e ".[milp]"`.

| `backend` | Package | Technique |
|---|---|---|
| `"highs"` (default) | `scipy` (`scipy.optimize.milp`) | HiGHS: simplex + branch and bound |
| `"cpsat"` | `ortools` | Google CP-SAT: SAT techniques + linear relaxation; integer gains only |
| `"scip"` | `pyscipopt` | SCIP: simplex + branch and bound |

## Options

| Option | Default | Meaning |
|---|---|---|
| `backend` | `"highs"` | which solver |
| `time_limit` | `60.0` | seconds for the solver (`None` = no limit). When it runs out, the best solution found so far is returned (`status="time_limit"`), with a bound on how good the optimum can be |
| `threads` | `None` | CPU threads (`None` = the solver's default; only used by `cpsat`) |
| `compress` | `True` | solve the matrix with identical consecutive rows and columns merged (`rectapprox/compress.py`): same optimum, far fewer variables |
| `reduce` | `False` | drop the rectangles with a border that does not add gain (same optimum, fewer variables) |
| `max_variables` | `None` | if the model would have more variables, it is not built: `milp_result` returns `status="too_large"` and `solve` raises `ModelTooLarge` (`None` = no limit) |

## Size

The number of variables grows like N²·C²/4, so the model can get huge. On the compressed
synthetic samples: half have fewer than 200 variables, but the largest staircase shapes
(which barely compress) reach ~590,000 variables and ~135 million nonzeros (several GB of
memory). `max_variables` avoids building such models.

## First comparison of the backends

k = 4, time limit 10 s, the 524 synthetic samples with at most 20,000 variables
(compressed). All backends found the same error whenever they proved the optimum.

| `backend` | mean time | 90th percentile | optimum not proven in 10 s |
|---|---|---|---|
| `scip` | 0.35 s | 0.67 s | 1 |
| `highs` | 0.40 s | 0.94 s | 2 |
| `cpsat` | 0.77 s | 2.38 s | 4 |

Up to 1,000 variables every backend takes < 0.1 s; between 5,000 and 20,000, 3.6–7 s on
average. (HiGHS called directly through `highspy` was also tried: same engine, slightly
slower than through scipy, so it was dropped.)

In the benchmark (`experiments/benchmark.py`), the variants `milp-highs`, `milp-scip`,
`milp-cpsat` and `milp-reduce` use `max_variables=50000`; when one of them runs with other
methods, the summary shows how far each method is from the optimum on the samples where the
MILP proved it.

On the 604 synthetic samples the optimum was proven in 545 for k = 4 and 5. It is the dashed line
in the charts of [`results/Synthetic/`](../../../../results/Synthetic/). To draw that line in
another run without solving the MILP again, pass a run that has it:
`--reference results/<milp-run>`.
