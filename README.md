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
| `"guillotine"` | any | k ≤ 3: yes · k ≥ 4: nearly always | straight cuts (`"exact"` is the same, limited to k ≤ 3) |
| [`"strips"`](src/rectapprox/solvers/strips/README.md) (= `"auto"`, the default) | any | no | one strip per row or column, then join neighbours down to k |
| `"beam"` | any | k ≤ 2: yes | add rectangles one by one, keeping the best partial solutions |
| `"chords"` | any | if k ≥ `k_zero` (error 0) | cut the shape into its fewest rectangles, then merge down to k |
| `"milp"` | any | yes, if it finishes in time | integer programming with an optional solver; a reference |

**Which one to use:** the default, `"strips"`, takes about 0.5 ms for any k. For k ≤ 3, choose
`"guillotine"` if you need the guaranteed optimum (a few ms). Each method is explained in
[`src/rectapprox/solvers/`](src/rectapprox/solvers/README.md).

### Strips in short

The fastest method for k ≥ 2, and the one with the lowest error among the fast ones for k = 4
and 5:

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

## Results

Mean relative error · mean time per instance, on the compressed matrix (the default).

**Synthetic instances** (604, up to 50 × 50; run `results/Synthetic/`):

| k | `guillotine` | `strips` | `beam` | `chords` |
|---|---|---|---|---|
| 1 | **26.6 %** · 0.3 ms | 26.9 % · 0.5 ms | **26.6 %** · 1.2 ms | 32.8 % · 1.9 ms |
| 2 | **12.7 %** · 1.4 ms | 13.0 % · 0.5 ms | **12.7 %** · 1.8 ms | 16.4 % · 1.9 ms |
| 3 | **6.7 %** · 5.1 ms | 7.3 % · 0.5 ms | 7.0 % · 2.4 ms | 8.7 % · 1.9 ms |
| 4 | **3.8 %** · 34 ms | 4.5 % · 0.5 ms | 4.9 % · 2.7 ms | 5.1 % · 1.9 ms |
| 5 | **2.5 %** · 54 ms | 3.1 % · 0.4 ms | 4.0 % · 2.8 ms | 3.3 % · 1.9 ms |

For k ≤ 3 the error of `guillotine` is the optimum. For k = 4 and 5 the optimum was proven by a
MILP solver in 545 instances: it is the **dashed line** in the charts of `results/Synthetic/`. The
other 59, large shapes with staircase edges, are too big for it, and there the line uses the best
solution found. Instances solved to the proven optimum:

| k | `guillotine` | `strips` | `beam` | `chords` | out of |
|---|---|---|---|---|---|
| 3 | 604 | 412 | 483 | 308 | 604 |
| 4 | 545 | 424 | 367 | 352 | 545 |
| 5 | 539 | 446 | 329 | 395 | 545 |

**FloorSet-Prime blocks** (6,398; run `results/FloorSet-Prime/`):

| k | `guillotine` | `strips` | `beam` | `chords` |
|---|---|---|---|---|
| 1 | 8.7 % · 0.2 ms | 8.7 % · 0.3 ms | 8.7 % · 0.5 ms | 10.3 % · 0.6 ms |
| 2 | 0.3 % · 0.5 ms | 0.3 % · 0.3 ms | 0.3 % · 0.6 ms | 0.4 % · 0.6 ms |
| 3 | 0 % · 1.2 ms | 0 % · 0.3 ms | 0 % · 0.6 ms | 0 % · 0.6 ms |

These blocks are much easier: 61 % are plain rectangles and all of them can be covered exactly
with at most 3.

How the methods improved step by step is in the
[history of improvements](src/rectapprox/solvers/README.md#history-of-improvements).

## Status

| Feature | Status |
|---|---|
| `solve` for any k, with the methods above | ✅ available |
| Choosing k automatically: `solve(M)` uses as many rectangles as needed for error 0 (`k_zero`), at most `max_k = 4` | ✅ available |
| Error evaluation, shape checks, compression | ✅ available |
| A criterion for k that balances error and number of rectangles | planned |
| Non-uniform weights in the test instances | planned (the library already accepts them) |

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
| `method` | Algorithm: `"auto"` (default: today `"strips"` for every k), `"guillotine"`, `"exact"` (the same, only k = 1, 2, 3), `"strips"`, `"beam"`, `"chords"` or `"milp"` (needs `pip install -e ".[milp]"`). See [Methods](#methods). |
| `max_k` | Upper limit for `k` when `k` is not given (default 4). |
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
its options written out (`guillotine`, `strips`, `beam`, `beam-plain`, `chords-merge`, `milp-highs`…), so its
meaning never changes. `beam` and `beam-plain` only differ in how the beam ranks partial
solutions: `beam` uses `score="optimistic"` (the default: gain + the best candidate it can
still take) and `beam-plain` uses `score="gain"` (gain only); see
[`src/rectapprox/solvers/beam/README.md`](src/rectapprox/solvers/beam/README.md#score-optimistic-default-vs-gain). To try a modification of an algorithm, add it as a new option value
in the solver and a new line in `variants.py`, then compare the variants side by side.
When two variants would compute exactly the same for some `k` (for instance, an option that
only matters for `k = 1`), only the first one is run and the summary says so.

```bash
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1 2 3 --method guillotine strips beam
.venv/bin/python experiments/benchmark.py run --k 2 --method beam beam:beam_width=50   # one-off option
.venv/bin/python experiments/benchmark.py run --samples samples/synthetic --k 1 --groups families realistic
.venv/bin/python experiments/benchmark.py run --k 4 5 --method strips beam --reference results/<milp-run>   # optima from a MILP run
.venv/bin/python experiments/benchmark.py show results/<run-folder>
```

Each run writes `results/<date>_<methods>_k<ks>/` with `run.json` (what was run: command,
code version, every option of every variant), `results.csv` (one row per instance,
`k` and method), `summary.txt` (mean error per group of shapes and size level, Spearman correlation between
`k_zero` and the error, summary per size level and shape family, including a check
that the error is 0 whenever `k ≥ k_zero`, and a side-by-side comparison of methods) and
images in `png/all/` and `png/<group>/` (worst solutions, best ones with error > 0, and
some random ones) and `charts/k<k>.png` (method comparison: error vs time, time and error
vs matrix size, error per group of instances; a dashed line marks the optimum where an
exact method or a MILP proved it, in this run or in the `--reference` runs, and the best
solution found elsewhere). `experiments/compare_methods.ipynb` shows the
same comparison for one or several runs, one section per `k`, plus more detail (misses,
group × size table, error against `k_zero`).

Runs included in the repository:

| Folder | Contents |
|---|---|
| `results/Synthetic/` | `guillotine`, `strips`, `beam` and `chords` on the synthetic instances, k = 1 to 5. In the charts, the dashed line is the optimum (from `guillotine` for k ≤ 3, from the MILP for k = 4 and 5). The charts of k = 4 and 5 leave out `guillotine`, whose rows are in `results.csv` |
| `results/FloorSet-Prime/` | the same methods on the FloorSet-Prime blocks, k = 1 to 3 |

```
src/rectapprox/   the library (only depends on numpy)
src/samplegen/    test-instance generation and converters (not needed to use the library)
tests/            automated tests
experiments/      benchmark, variants, charts, notebooks, visualisation
samples/          test instances, one folder per source
```
