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

## Status

| Feature | Status |
|---|---|
| `solve` with k = 1 (exact) | ✅ available |
| `solve` with k = 2 (exact) | in progress |
| `solve` with k ≥ 3 (heuristic) | planned |
| Error evaluation, shape checks | ✅ available |

## Installation

Requires Python ≥ 3.10. The library itself only depends on **numpy**.

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
.venv/bin/pip install -e .            # the library
.venv/bin/pip install -e ".[dev]"     # + pytest, to run the tests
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
| `k` | Maximum number of rectangles (integer ≥ 1). |
| `weights` | Optional, same shape as the matrix, all values > 0: the cost of each cell. `None` = every cell weighs 1. |
| `method` | Algorithm: `"auto"` (default: the best available for `k`) or a specific one, e.g. `"exact"`. |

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

## Test instances

The repository includes tools to build test instances (a synthetic generator and a
converter for the public FloorSet-Prime dataset). Each instance stores `k_zero`, the
minimum number of rectangles that cover it exactly, i.e. how hard it is. See
[`samples/README.md`](samples/README.md).

```bash
.venv/bin/python -m samplegen synthetic --clean
```

## Development

```bash
.venv/bin/pip install -e ".[dev,experiments]"
.venv/bin/pytest                                   # run the tests
.venv/bin/python experiments/render_samples.py     # overview images of the samples
```

### Evaluating algorithms

`experiments/benchmark.py` runs one or several methods and values of `k` on sets of test
instances and reports the error and running time:

```bash
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1 2 3 --method auto exact
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1 --groups families realistic
.venv/bin/python experiments/benchmark.py show results/<run-folder>
```

Each run writes `results/<date>_<methods>_k<ks>/` with `results.csv` (one row per instance,
`k` and method), `summary.txt` (mean error per group of shapes and size level, Spearman correlation between
`k_zero` and the error, summary per size level and shape family, including a check
that the error is 0 whenever `k ≥ k_zero`, and a side-by-side comparison of methods) and
images in `png/all/` and `png/<group>/` (worst solutions, best ones with error > 0, and
some random ones). `experiments/explore_results.ipynb`
loads a `results.csv` for further analysis (tables and plots).

```
src/rectapprox/   the library (only depends on numpy)
src/samplegen/    test-instance generation and converters (not needed to use the library)
tests/            automated tests
experiments/      benchmark, results notebook, visualisation
samples/          test instances, one folder per source
```
