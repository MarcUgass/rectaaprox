# rectapprox

Approximate a rectilinear shape, given as a boolean matrix, with **at most *k* disjoint
rectangles**, minimizing the error.

Typical use: an approximate floorplanner assigns the pixels of a chip to modules, and
each module ends up as an irregular pixel region. `rectapprox` turns each module into a
simple shape made of a few rectangles.

```
input (module pixels)        k = 1 (error 6)             k = 2 (error 3)
. . . . . . . . .            . . . . . . . . .           . . . . . . . . .
. # # # # # . . .            . A A A A A . . .           . A A A A A . . .
. # # # # # . . .            . A A A A A . . .           . A A A A A . . .
. # # # # # . . .            . A A A A A . . .           . A A A A A . . .
. # # # # . . . .            . A A A A a . . .           . A A A A a . . .
. # # # . . . . .            . A A A a a . . .           . B B # . . . . .
. # # . . . . . .            . # # . . . . . .           . B B . . . . . .
. # . . . . . . .            . # . . . . . . .           . B b . . . . . .
. . . . . . . . .            . . . . . . . . .           . . . . . . . . .

# module cell left out (defect)    A, B covered module cell    a, b covered empty cell (excess)
```

**Error** = cells covered that are not part of the module (*excess*) + module cells left
uncovered (*defect*). Optionally every cell can have a weight; the error is then the
total weight of the misclassified cells.

## Methods

`solve` can use several algorithms (`method=...`). All of them work on any module and differ
in speed and in how close they get to the optimum:

| `method` | k | Optimal? | Idea |
|---|---|---|---|
| [`"guillotine"`](src/rectapprox/solvers/guillotine/README.md) | any | k ≤ 3: yes · k ≥ 4: nearly always | straight cuts |
| [`"strips"`](src/rectapprox/solvers/strips/README.md) (= `"auto"`, the default) | any | no | one strip per row or column, then join neighbours down to k |
| [`"chords"`](src/rectapprox/solvers/chords/README.md) | any | if k ≥ `k_zero` (error 0) | cut the shape into its fewest rectangles, then merge down to k |
| [`"milp"`](src/rectapprox/solvers/milp/README.md) | any | yes, if it finishes in time | integer programming with an optional solver |

**Which one to use:** the default, `"strips"`, takes about 0.5 ms for any k. For k ≤ 3, choose
`"guillotine"` if you need the guaranteed optimum (a few ms). Each method is explained in
[`src/rectapprox/solvers/`](src/rectapprox/solvers/README.md).

### Strips in short

The fastest method, close to the optimum:

```
1. best strip of every row     2. join neighbours, always the cheapest pair, until k are left

A A A A A                      A A A A A      A A A A A      A A A A A
A A A A A                      A A A A A      A A A A A      A A A A A
A A A A A                      A A A A A      A A A A A      A A A A A
B B B B                        A A A A a      A A A A a      A A A A a
C C C                          C C C          C C #          C C #
D D                            D D            C C            C C
E                              E              E              C c

error 0, 5 strips              error 1        error 2        error 3 = the optimum for k = 2
```

Each time two strips are joined, the best columns for the joined rows are computed again. The
same is done by columns, and the better solution is returned. The time is proportional to the
number of cells of the matrix and does not grow with k.
[Full explanation](src/rectapprox/solvers/strips/README.md).

## Status

| Feature | Status |
|---|---|
| `solve` for any k, with the methods above | ✅ available |
| Choosing k automatically: `solve(M)` uses as many rectangles as needed for error 0 (`k_zero`), at most `max_k = 4` | ✅ available |
| Error evaluation, shape checks, compression | ✅ available |
| A criterion for k that balances error and number of rectangles | planned |
| Weights from the Hanan grid (cell weight = height × width) | planned (the library already accepts weights) |
| New test instances | in preparation |

## Installation

Requires Python ≥ 3.10. The library itself only depends on **numpy**.

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
.venv/bin/pip install -e .            # the library
.venv/bin/pip install -e ".[dev]"     # + pytest, to run the tests
.venv/bin/pip install -e ".[milp]"    # + MILP solvers, for method="milp" (optional)
```

It can also be installed directly from the repository in another project:

```bash
pip install git+<repository-url>
```

## Quick start

```python
import numpy as np
from rectapprox import solve, evaluate

M = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 1, 1, 1, 1, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
])

rects = solve(M, k=1)
print(rects)                 # [Rectangle(r1=1, r2=6, c1=1, c2=6)]

fast = solve(M, k=2, method="strips")
print(evaluate(M, fast).total)                       # 3 (the optimum)

auto = solve(M)              # k not given: k_zero(M) = 5 > max_k, so at most 4 rectangles
print(len(auto), evaluate(M, auto).total)            # 4 1

report = evaluate(M, rects)
print(report.total, report.excess, report.defect)   # 6 3 3
print(f"{report.relative:.0%}")                      # 24% of the module's weight

for r in rects:
    print(M[r.slices])       # the part of M covered by each rectangle
```

## Input

| Argument | Meaning |
|---|---|
| `matrix` | 2D array-like of 0/1 or booleans (lists or numpy). Row 0 is the top row. `1` = module cell, `0` = anything else. It may have a margin of 0s around the module. |
| `k` | Maximum number of rectangles (integer ≥ 1). `None` (default): chosen from the shape, `min(k_zero, max_k)`, where `k_zero` is the fewest rectangles that cover the module exactly (`k_zero(matrix)`, also `choose_k(matrix, max_k)`). If `k_zero` is not defined (several pieces, holes), `max_k` is used. |
| `weights` | Optional, same shape as the matrix, all values > 0: the cost of each cell. `None` = every cell weighs 1. |
| `method` | Algorithm: `"auto"` (default: today `"strips"` for every k), `"guillotine"`, `"strips"`, `"chords"` or `"milp"` (needs `pip install -e ".[milp]"`). See [Methods](#methods). |
| `max_k` | Upper limit for `k` when `k` is not given (default 4). |
| `**options` | Settings of the chosen method, e.g. `solve(M, 6, method="milp", time_limit=1)`. |

The algorithms are designed for a module that is a single piece without holes (a simple
rectilinear polygon), which can be checked with `is_simple_module(matrix)`.

## Output

`solve` returns a list of at most `k` disjoint `Rectangle` objects. Bounds follow Python
slicing (end excluded): `Rectangle(r1, r2, c1, c2)` covers rows `r1 … r2-1` and columns
`c1 … c2-1`, so `M[rect.slices]` is exactly the covered part.

```python
r.r1, r.r2, r.c1, r.c2      # bounds
r.height, r.width, r.n_cells
r.overlaps(other), r.touches(other)
```

## Measuring a solution

`evaluate(matrix, rects, weights=None)` returns an `ErrorReport`:

| Field | Meaning |
|---|---|
| `total` | excess + defect |
| `excess` | weight of covered cells that are not part of the module |
| `defect` | weight of module cells left uncovered |
| `relative` | `total` / weight of the module (0 = perfect, 1 = as bad as no rectangle) |
| `module_weight` | total weight of the module cells |

It raises an error if the rectangles overlap or do not fit in the matrix.

## Other tools in the library

- `SummedAreaTable(matrix, weights=None)`: the gain of any rectangle (module weight
  covered minus empty weight covered) in constant time; the building block of the solvers.
- Shape checks: `is_connected`, `has_holes`, `is_simple_module`, `touches_all_borders`,
  `bounding_box`.
- `rectapprox.compress.compress(matrix, weights=None)`: merges identical consecutive rows
  and columns (same optimum, smaller matrix). Every method has the option `compress`
  (on by default in all of them).

## Test instances

The format of the test instances (one JSON file per instance, with its matrix, weights and
`k_zero`) and the tools to read and write them (`src/samplegen/`) are described in
[`samples/README.md`](samples/README.md). A new set of instances is in preparation.

## Development

```bash
.venv/bin/pip install -e ".[dev,experiments]"
.venv/bin/pytest                                   # run the tests
```

### Evaluating algorithms

`experiments/benchmark.py` runs one or several methods and values of `k` on sets of test
instances and reports the error and running time. Methods are given by the names of
**variants** defined in `experiments/variants.py`: each name is a method of `solve` with all
its options written out (`guillotine`, `strips`, `chords`, `milp-highs`…), so its meaning never
changes. To try a modification of an algorithm, add it as a new option value in the solver
and a new line in `variants.py`, then compare the variants side by side. When two variants
would compute exactly the same for some `k` (for instance, an option the method ignores), only
the first one is run and the summary says so.

```bash
.venv/bin/python experiments/benchmark.py run --samples samples/<source> --k 1 2 3 --method guillotine strips chords
.venv/bin/python experiments/benchmark.py run --samples samples/<source> --k 4 --method strips milp-highs:time_limit=1   # one-off option
.venv/bin/python experiments/benchmark.py show results/<run-folder>
```

Each run writes `results/<date>_<methods>_k<ks>/` with `run.json` (what was run: command,
code version, every option of every variant), `results.csv` (one row per instance, `k` and
method), `summary.txt` (summary per size level and per `k_zero`, with a check that the error
is 0 whenever `k ≥ k_zero`, and a side-by-side comparison of methods, also against the
optimum where an exact method or a MILP proved it), images in `png/` (worst solutions, best
ones with error > 0, and some random ones) and `charts/k<k>.png` (error vs time, time and
error vs matrix size, error per source; a dashed line marks the optimum).
`experiments/compare_methods.ipynb` shows the same comparison for one or several runs.

```
src/rectapprox/   the library (only depends on numpy)
src/samplegen/    test-instance files: format, reading and writing (not needed to use the library)
tests/            automated tests
experiments/      benchmark, variants, charts, notebook
samples/          test instances, one folder per source
```
