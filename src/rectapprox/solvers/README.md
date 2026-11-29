# Solvers

Each folder is one **method** of `solve(matrix, k, weights=None, method="auto")`.

| Method | Folder | k | Optimal? | Idea |
|---|---|---|---|---|
| `"exact"` | [`exact/`](exact/README.md) | 1, 2, 3 | ✅ yes | Kadane's method, or every rectangle with `k1_algorithm="brute"` (k = 1); one guillotine cut and the best rectangle on each side (k = 2); a first cut with one rectangle on one side and the best pair on the other (k = 3) |
| `"greedy"` | [`greedy/`](greedy/README.md) | any | no | Best rectangle, forbid its cells, repeat |
| `"beam"` | [`beam/`](beam/README.md) | any | k = 2: yes · k ≥ 3: no | Add one rectangle at a time keeping the best partial solutions (ranked by their gain + the best rectangle they can still take); candidates = best rectangle of every band |
| `"auto"` | — | 1, 2, 3 | — | Picks the best available method for `k` (today: `exact`) |

Mean relative error and mean time per sample on the synthetic samples
(`results/Synthetic/`):

| k | exact | beam | greedy |
|---|---|---|---|
| 1 | 26.6 % · 0.4 ms | 26.6 % · 14 ms | 26.6 % · 3 ms |
| 2 | 12.7 % · 3 ms | 12.7 % · 19 ms | 16.1 % · 5 ms |
| 3 | **6.7 %** · 14 ms | 7.3 % · 23 ms | 12.5 % · 7 ms |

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
   `python experiments/benchmark.py run --k 1 2 3 --method exact greedy beam <variant>`
   (one-off options after a colon: `beam:beam_width=50`).

A **modification of an existing method** does not need a new folder: add it as a new value
of one of its options (the old behaviour stays available), give it a name in
`experiments/variants.py`, compare, and delete whichever loses.
