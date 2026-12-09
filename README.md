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
| `solve` with k = 1, 2, 3: exact (optimal) solvers, used by default | ✅ available |
| `solve` with any k: heuristic `method="beam"` | ✅ available |
| `solve` with any k: exact `method="milp"` with an optional MILP solver (a reference for small and medium matrices) | ✅ available (comparing solvers) |
| Error evaluation, shape checks | ✅ available |
| Default method for k ≥ 4, choosing k automatically, non-uniform weights in the test instances | planned |

### Results

Mean relative error · mean time per instance, every method on the compressed matrix
(the default; runs `results/Synthetic/` and `results/FloorSet-Prime/`):

Synthetic instances (604):

| k | exact (default) | beam |
|---|---|---|
| 1 | 26.6 % · 0.5 ms | 26.6 % · 2.6 ms |
| 2 | 12.7 % · 1.7 ms | 12.7 % · 3.3 ms |
| 3 | 6.7 % · 6.3 ms | 7.05 % · 4.4 ms |

Synthetic instances with k = 4 and 5, against the optimum proven by the MILP (HiGHS,
60 s limit). Only the 542 instances where every method finished are compared: the other 62,
all staircase-shaped `realistic` instances, give models with more than 50,000 variables and
were not solved.

| k | optimum (`milp`) | beam | beam-plain |
|---|---|---|---|
| 4 | 3.2 % · 993 ms | 4.1 % · 2.4 ms | 5.3 % · 1.5 ms |
| 5 | 1.9 % · 988 ms | 3.3 % · 2.6 ms | 4.7 % · 1.5 ms |

Beam reaches the optimum in 367 of 545 instances with k = 4 and in 329 with k = 5 (on
average 0.9 % and 1.4 % of the module weight above it). The MILP time is very uneven: the
median is about 14 ms, but the largest models take tens of seconds.

FloorSet-Prime blocks (6,398):

| k | exact (default) | beam |
|---|---|---|
| 1 | 8.8 % · 0.2 ms | 8.8 % · 0.3 ms |
| 2 | 0.3 % · 0.5 ms | 0.3 % · 0.5 ms |
| 3 | 0 % · 1.1 ms | 0 % · 0.5 ms |

Every FloorSet-Prime block can be covered exactly by at most 3 rectangles, so the exact
solver reaches error 0 with k = 3; the synthetic instances are much harder.

How it got here (synthetic instances, k = 3; details for every k in
[`src/rectapprox/solvers/README.md`](src/rectapprox/solvers/README.md#history-of-improvements)):

| Step | Best error | Time |
|---|---|---|
| greedy (first baseline, removed) | 12.5 % | 8 ms |
| beam search, varied candidates + optimistic score | 7.3 % | 25 ms |
| exact solver (two levels of guillotine cuts) | 6.7 % (optimal) | 15 ms |
| + compression of identical rows and columns | 6.7 % (optimal) | **6 ms** |

For k = 1 the time went from ~80 ms (brute force) to 0.3 ms (Kadane's method + compression),
and for k = 2 from 24.8 ms to 1.6 ms.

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
| `method` | Algorithm: `"auto"` (default: the best available for `k`), `"exact"` (k = 1, 2, 3), `"beam"` (any k), `"milp"` (any k, exact if it finishes in time; needs `pip install -e ".[milp]"`). See [`src/rectapprox/solvers/`](src/rectapprox/solvers/README.md). |
| `**options` | Settings of the chosen method, e.g. `solve(M, 3, method="beam", beam_width=20)`. |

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
instances and reports the error and running time. Methods are given by the names of
**variants** defined in `experiments/variants.py`: each name is a method of `solve` with all
its options written out (`exact`, `exact-brute`, `beam`, `beam-plain`, `milp-highs`…), so its
meaning never changes. `beam` and `beam-plain` only differ in how the beam ranks partial
solutions: `beam` uses `score="optimistic"` (the default: gain + the best candidate it can
still take) and `beam-plain` uses `score="gain"` (gain only); see
[`src/rectapprox/solvers/beam/README.md`](src/rectapprox/solvers/beam/README.md#score-optimistic-default-vs-gain). To try a modification of an algorithm, add it as a new option value
in the solver and a new line in `variants.py`, then compare the variants side by side.
When two variants would compute exactly the same for some `k` (for instance, an option that
only matters for `k = 1`), only the first one is run and the summary says so.

```bash
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1 2 3 --method exact beam beam-plain
.venv/bin/python experiments/benchmark.py run --k 2 --method beam beam:beam_width=50   # one-off option
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1 --groups families realistic
.venv/bin/python experiments/benchmark.py show results/<run-folder>
```

Each run writes `results/<date>_<methods>_k<ks>/` with `run.json` (what was run: command,
code version, every option of every variant), `results.csv` (one row per instance,
`k` and method), `summary.txt` (mean error per group of shapes and size level, Spearman correlation between
`k_zero` and the error, summary per size level and shape family, including a check
that the error is 0 whenever `k ≥ k_zero`, and a side-by-side comparison of methods) and
images in `png/all/` and `png/<group>/` (worst solutions, best ones with error > 0, and
some random ones) and `charts/k<k>.png` (method comparison: error vs time, time and error
vs matrix size, error per group of instances). `experiments/compare_methods.ipynb` shows the
same comparison for one or several runs, one section per `k`, plus more detail (misses,
group × size table, error against `k_zero`). `results/Synthetic/` and
`results/FloorSet-Prime/` are the reference runs (every method on the compressed
matrix; `Synthetic/` also has the MILP variants with k = 1 to 5); older runs are in the
commit history.

```
src/rectapprox/   the library (only depends on numpy)
src/samplegen/    test-instance generation and converters (not needed to use the library)
tests/            automated tests
experiments/      benchmark, variants, charts, notebooks, visualisation
samples/          test instances, one folder per source
```
