# Greedy peeling (`method="greedy"`)

A simple heuristic for any `k`: take the best rectangle, forbid its cells, repeat.

```
for i = 1 .. k:
    R = best single rectangle of the matrix      (as in k = 1)
    keep R
    forbid the cells of R                         (no later rectangle may touch them)
stop early if no rectangle with a positive gain is left
```

Forbidding a cell means giving it a hugely negative gain, so any rectangle that touches it
is never chosen; the rectangles are therefore always disjoint.

```
k = 1:  best rectangle          k = 2:  forbid it, best of what is left
. # # # # # . . .               . A A A A A . . .
. # # # # # . . .               . A A A A A . . .
. # # # # # . . .               . A A A A A . . .
. # # # # . . . .        →      . A A A A a . . .
. # # # . . . . .               . A A A a a . . .
. # # . . . . . .               . B B . . . . . .      error 4
. # . . . . . . .               . B b . . . . . .      (optimum for k = 2: 3)
```

Option `compress` (default `True`) runs it on the matrix with identical consecutive rows
and columns merged (`rectapprox/compress.py`): the **same result**, 4–15× faster. Each step
is an exact best-rectangle search, and forbidding a rectangle made of whole groups keeps
the rows of each group identical, so the compression stays exact at every step.

## Strengths and limits

- ✅ Very simple, easy to follow, and fast (it only solves k = 1 a few times).
- ✅ Always valid (disjoint rectangles) and never worse with more rectangles.
- ❌ **It commits to the first rectangle.** The best rectangle on its own is not always
  part of the best set. Two blocks separated by a gap:

  ```
  # # . # #      greedy, k = 2: the best single rectangle covers both blocks and the gap;
  # # . # #      then nothing useful is left → error 2 (the gap)
                 best pair: one rectangle per block → error 0
  ```

Beam search (`method="beam"`) is the same idea, but keeps several partial solutions open
instead of one, which avoids most of these traps.

## Results (synthetic samples)

| k | greedy | beam | exact |
|---|---|---|---|
| 2 | 16.1 % · 1.3 ms | 12.7 % · 3.6 ms | 12.7 % · 1.6 ms |
| 3 | 12.5 % · 1.9 ms | 7.05 % · 4.6 ms | 6.7 % · 6.0 ms |

(mean relative error · mean time per sample, all on the compressed matrix). Greedy is the
simplest method and the fastest, a useful baseline, but for k ≤ 3 the exact solver gives
the optimum in a few ms. Possible improvements (moving edges, re-placing one rectangle at a time, starting
from the exact pair) are being considered.
