# Solvers

Each folder is one **method** of `solve(matrix, k, weights=None, method="auto")`.

| Method | Folder | k | Optimal? | Idea |
|---|---|---|---|---|
| `"exact"` | [`exact/`](exact/README.md) | 1, 2, 3 | ✅ yes | Kadane's method, or every rectangle with `k1_algorithm="brute"` (k = 1); one guillotine cut and the best rectangle on each side (k = 2); a first cut with one rectangle on one side and the best pair on the other (k = 3) |
| `"beam"` | [`beam/`](beam/README.md) | any | k = 2: yes · k ≥ 3: no | Add one rectangle at a time keeping the best partial solutions (ranked by their gain + the best rectangle they can still take); candidates = best rectangle of every band |
| `"milp"` | [`milp/`](milp/README.md) | any | ✅ yes, if it finishes within `time_limit` | One 0/1 variable per rectangle with a positive gain, "at most one per cell" and "at most k" rules, solved by an optional MILP solver (HiGHS, SCIP, CP-SAT); slow on large matrices, used as a reference |
| `"auto"` | — | 1, 2, 3 | — | Picks the best available method for `k` (today: `exact`) |

Mean relative error and mean time per sample on the synthetic samples (all on the
compressed matrix, the default):

| k | exact | beam |
|---|---|---|
| 1 | 26.6 % · 0.3 ms | 26.6 % · 2.6 ms |
| 2 | 12.7 % · 1.6 ms | 12.7 % · 3.6 ms |
| 3 | **6.7 %** · 6.0 ms | 7.05 % · 4.6 ms |

For k ≤ 3 the exact solver is the reference to beat (optimal, and usually the fastest).

## Common building blocks

All solvers use the same tools from the library:

- **Gain of a rectangle**: weight of the module cells it covers minus weight of the empty
  cells it covers. For disjoint rectangles,
  `error = total module weight − sum of their gains`, so maximizing the total gain is the
  same as minimizing the error.
- **`SummedAreaTable`** (`rectapprox/sat.py`): gives the gain of any rectangle in 4
  operations, whatever its size. It is built once per matrix and queried millions of times.
- **`evaluate`** (`rectapprox/error.py`): the independent "judge" used in the tests to
  check the solutions.
- **`compress`** (`rectapprox/compress.py`): optional preprocessing that merges identical
  consecutive rows and columns (each merged cell weighs as much as the cells it stands
  for), so a solver works on a smaller matrix; `expand` stretches its rectangles back. The
  optimum does not change (see the proof in the module). Every method has the option
  `compress`, on by default: `exact` gives the same result, faster; `beam`
  is faster and usually better (fewer near-copies among its candidates). `solve_compressed(solver, M, k)` wraps
  any solver this way. For now it only merges without weights or with all weights equal.

## Adding a new method

1. Create a folder `solvers/<method>/` with the code, an `__init__.py` and a `README.md`
   explaining the idea.
2. Register it in `METHODS` in `rectapprox/solve.py` (a function
   `(matrix, k, weights, **options)` returning a list of `Rectangle`; the options are the
   method's own settings, passed through `solve`).
3. Add tests in `tests/` (ideally against an exact solver or a brute-force search on
   small matrices).
4. Give it a name in `experiments/variants.py` (the method with all its options) and
   compare it with the other methods:
   `python experiments/benchmark.py run --k 1 2 3 --method exact beam <variant>`
   (one-off options after a colon: `beam:beam_width=50`).

A **modification of an existing method** does not need a new folder: add it as a new value
of one of its options (the old behaviour stays available), give it a name in
`experiments/variants.py`, compare, and delete whichever loses.

## History of improvements

How the methods got better, step by step. Every row was measured with
`experiments/benchmark.py` on the 604 synthetic samples (mean relative error · mean time
per sample), all on the same computer; times from different runs vary by about ±10 %.

### k = 1 (always optimal: only the time changes)

| Step | Idea | Time |
|---|---|---|
| 1. Brute force | try every rectangle (N²·C²), each scored in O(1) with the summed-area table | ~80 ms |
| 2. Kadane's method | for every pair of rows, one pass over the columns with a running minimum (N²·C) | 0.4 ms (×200) |
| 3. Transpose if C < N | the cost N²·C is smaller with the short side as rows | ×1.2 on elongated matrices |
| 4. Compression | merge identical consecutive rows and columns before solving | **0.3 ms** |

### k = 2 (always optimal)

| Step | Idea | Time |
|---|---|---|
| 1. Guillotine cut + "notebooks" | two disjoint rectangles are always split by a straight line; the best rectangle on each side of every cut, noted in one pass and read with a running maximum | 24.8 ms |
| 2. Kadane's trick in the notebooks | one pass over the columns per band of rows instead of every pair of columns | 3.3 ms (×7.5) |
| 3. Transpose if C < N | as for k = 1 | ×1.2 (×1.5 on FloorSet-Prime) |
| 4. Compression | as for k = 1 | **1.6 ms** |

### k = 3

| Step | Idea | Error | Time |
|---|---|---|---|
| 1. Heuristics only | beam search (below) | 7.3 % | 25 ms |
| 2. Exact solver | three disjoint rectangles are always split by a straight cut: a first cut, one rectangle on one side and the best pair on the other, from tables of corners, strips and half-planes (N²·C + N·C²) | **6.7 % (optimal)** | 15 ms |
| 3. Compression | as for k = 1 | 6.7 % | **6.0 ms** |

### Heuristics (any k), with k = 3

| Step | Idea | Error | Time |
|---|---|---|---|
| greedy (removed on 2026-12-07: far behind beam) | best rectangle, forbid its cells, repeat | 12.5 % | 8 ms |
| greedy + compression | same result (each step is an exact search that keeps the groups of rows) | 12.5 % | **1.9 ms** |
| beam, candidates = the 200 best rectangles | they are near-copies of the same rectangle and cannot be combined | 22.2 % | ~22 ms |
| beam, candidates = best rectangle of every band | varied candidates: the pieces of good solutions are in the pool | 9.7 % | 15 ms |
| + optimistic score | rank partial solutions by what they have + the best candidate they can still take (exact for k = 2) | 7.3 % | 25 ms |
| + compression | fewer and more varied candidates | **7.05 %** | **4.6 ms** |

On FloorSet-Prime, whose shapes have many repeated rows and columns, compression made the
exact k = 3 solver 20× faster (18.6 → 0.9 ms) and beam 30× faster (11.7 → 0.4 ms).

