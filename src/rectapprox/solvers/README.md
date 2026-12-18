# Solvers

Each folder is one **method** of `solve(matrix, k=None, weights=None, method="auto")`.

| Method | Folder | k | Optimal? | Idea |
|---|---|---|---|---|
| `"guillotine"` | [`guillotine/`](guillotine/README.md) | any | k ≤ 3: ✅ yes · k ≥ 4: best solution separable by straight cuts (misses "pinwheels") | Straight cuts. k = 1: Kadane's method; k = 2: one cut and the best rectangle on each side; k = 3: a first cut with one rectangle on one side and the best pair on the other; k ≥ 4: tables of the best 1, 2… k rectangles inside every region, combined over every cut |
| `"chords"` | [`chords/`](chords/README.md) | any | k ≥ `k_zero`: ✅ yes (error 0) · otherwise no | Cut the shape along chords into its fewest rectangles (`k_zero`), then drop or merge pieces down to k, whichever loses the least gain |
| `"strips"` | [`strips/`](strips/README.md) | any | no | The best strip of every row (or column), then drop or join neighbours down to k, whichever loses the least gain, computing the columns again at every join; the fastest |
| `"milp"` | [`milp/`](milp/README.md) | any | ✅ yes, if it finishes within `time_limit` | One 0/1 variable per rectangle with a positive gain, "at most one per cell" and "at most k" rules, solved by an optional MILP solver (HiGHS, SCIP, CP-SAT); slow on large matrices |
| `"auto"` | — | any | — | The default method (today: `strips` for every k) |

## Which one to use

| Situation | Method | Why |
|---|---|---|
| k = 1, 2, 3 | `"guillotine"` | always optimal, in a few ms |
| k ≥ 4, fast | `"strips"` | about 0.5 ms, time linear in the number of cells, whatever k |
| k ≥ 4, lowest error | `"guillotine"` | nearly always optimal, but up to 1–2 s on large complex shapes |
| k ≥ `k_zero`, error 0 guaranteed | `"chords"` | builds the exact cover directly |
| proof of the optimum | `"milp"` | can be slow on large shapes: use `time_limit` |

`"auto"`, the default, uses `strips` for every k.

## Common building blocks

All solvers use the same tools from the library:

- **Gain of a rectangle**: weight of the module cells it covers minus weight of the empty
  cells it covers. For disjoint rectangles,
  `error = total module weight − sum of their gains`, so maximizing the total gain is the
  same as minimizing the error.
- **`SummedAreaTable`** (`rectapprox/sat.py`): gives the gain of any rectangle in 4
  operations, whatever its size. It is built once per matrix and queried millions of times.
- **`best_range` / `best_ranges`** (`rectapprox/ranges.py`): the best range of a band of rows
  or columns in one pass (Kadane's method in 1D); used by `strips`.
- **`evaluate`** (`rectapprox/error.py`): the independent "judge" used in the tests to
  check the solutions.
- **`compress`** (`rectapprox/compress.py`): optional preprocessing that merges identical
  consecutive rows and columns (each merged cell weighs as much as the cells it stands
  for), so a solver works on a smaller matrix; `expand` stretches its rectangles back. The
  optimum does not change (see the proof in the module). Every method has the option
  `compress`, on by default. `solve_compressed(solver, M, k)` wraps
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
   `python experiments/benchmark.py run --samples samples/<source> --k 1 2 3 --method guillotine strips <variant>`
   (one-off options after a colon: `milp-highs:time_limit=1`).

A **modification of an existing method** does not need a new folder: add it as a new value
of one of its options (the old behaviour stays available), give it a name in
`experiments/variants.py`, compare, and delete whichever loses.
