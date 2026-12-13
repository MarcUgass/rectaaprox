# Chord partition (`method="chords"`)

Cut the shape into its **fewest rectangles** (no error), then go down to `k` pieces.

```python
from rectapprox import solve
rects = solve(M, 4, method="chords")
```

## Step 1: the partition (`partition.py`)

A *good chord* is a horizontal or vertical segment inside the shape that joins two reflex
(concave) corners. For a single piece without holes:

1. Draw a largest set of good chords that do not cross or touch (a maximum independent set
   of the bipartite "crossing" graph, found from a maximum matching, König's theorem).
   Each chord removes two reflex corners.
2. From every other reflex corner, cut straight (horizontally) until the cut reaches the
   outline or an earlier cut. Each cut removes one more corner. All these cuts are drawn in
   one pass and the pieces are labelled once.

The result has exactly `k_zero = r − g + 1` rectangles (`r` reflex corners, `g` chords), the
minimum number that covers the shape exactly. Shapes with holes or several pieces skip
step 1: they still end up covered exactly, maybe with more pieces than needed.

## Step 2: down to k pieces (`solver.py`)

If `k ≥ k_zero` the partition is returned as it is (error 0). Otherwise, while there are
more than `k` pieces, every possible move is measured and the one that loses the least gain
is made:

- **drop** a piece: it loses the whole gain of the piece (its cells are left out);
- **merge** two pieces into the smallest rectangle holding both, if it overlaps no other
  piece: it loses only the 0s that the new rectangle covers.

Example with `k = 2` (gain = module cells covered − 0s covered):

```
partition (4 pieces)      step 1: merge C+D         step 2: merge B+CD
A A A A A A   A = 12      A A A A A A               A A A A A A
A A A A A A               A A A A A A               A A A A A A
B B B B . .   B = 8       B B B B . .               B B B B . .
B B B B . .               B B B B . .               B B B B . .
C C . . . .   C = 2       C C c . . .   c = a 0     B B b b . .
D D D . . .   D = 3       C C C . . .   covered     B B B b . .
```

- Step 1, options: drop A (−12), B (−8), C (−2), D (−3); merge A+B (−4: 4 zeros),
  B+C (−2), C+D (−1: 1 zero). A+C, A+D and B+D are not possible (the box would overlap
  another piece). Best: merge C+D.
- Step 2: drop A (−12), B (−8), CD (−4); merge A+B (−4), B+CD (−2: 2 new zeros). Best:
  merge B+CD.

Result: error 3 (3 zeros covered), the optimum for k = 2.

Keeping the k pieces with the most gain as they are (former variant `chords-keep`) was
tried and lost by far (k = 4: 13.4 % against 5.1 %): pure pieces can only leave cells out,
while merging covers a few 0s to keep many 1s, as the optimum does.

### Option `merge="chain"`

The default above is `merge="greedy"`. With `merge="chain"` the solver also tries this:
the pieces are split into **bands** by the horizontal lines that cross no piece (in a
staircase, one band per step). A dynamic programme chooses at most k groups of
consecutive bands; each group becomes the smallest rectangle holding its pieces, and bands
in no group are left uncovered. It finds the best such choice exactly, in B² · k steps
(B = number of bands). The same is done with vertical lines, and the best of the two and
the greedy merge is returned, so `"chain"` is never worse than `"greedy"`.

Mean relative error on the 604 synthetic samples:

| k | `chords-merge` (greedy) | `chords-chain` | samples where chain is better |
|---|---|---|---|
| 1 | 32.8 % | 31.9 % | 148 |
| 2 | 16.4 % | 16.1 % | 84 |
| 3 | 8.7 % | 8.5 % | 58 |
| 4 | 5.1 % | 5.0 % | 48 |
| 5 | 3.3 % | 3.3 % | 39 |

Most of the wins are in the `realistic` group (cut corners). The bands alone are worse than
the greedy merge more often than they are better (k ≥ 2): the two complement each other.
Time: 2.7 ms per sample against 2.5 ms. `"greedy"` stays the default; `"chain"` is kept as an option.

## Results

Synthetic samples (604), mean relative error; the last column counts the samples where each
method reaches the optimum proven by an exact method or a MILP (604 for k ≤ 3, 545 for
k = 4, 5); run [`results/Synthetic/`](../../../../results/Synthetic/):

| k | `chords` (`chords-merge`) | `beam` | `guillotine` | at the optimum (chords / beam / guillotine) |
|---|---|---|---|---|
| 3 | 8.7 % | 7.0 % | 6.7 % | 308 / 483 / 604 |
| 4 | 5.1 % | 4.9 % | 3.8 % | 352 / 367 / 545 |
| 5 | 3.3 % | 4.0 % | 2.5 % | 395 / 329 / 539 |

About 1.9 ms per sample on the compressed matrix (`compress=True`, the default; at most
~30 ms on the largest staircases).

Its strong point is `k ≥ k_zero`, where error 0 is guaranteed. For smaller k,
[`strips`](../strips/README.md) has a lower mean error and is faster.
