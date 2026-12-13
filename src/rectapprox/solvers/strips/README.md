# Strips (`method="strips"`)

The default method of `solve` (`method="auto"`). Cut the shape into one strip per row, then join neighbouring strips until only `k`
rectangles are left. It works for any `k`, takes about **0.5 ms** whatever the `k`, and for
k = 4 and 5 it has the lowest mean error of the fast methods (only `guillotine` is better,
and there it is about 75 to 120 times slower on average).

It is a heuristic: it does not guarantee the optimum. For k ≤ 3, `guillotine` does.

```python
from rectapprox import solve
rects = solve(M, 4)                       # strips is the default
rects = solve(M, 4, method="strips")      # the same
```

Contents: [the idea](#the-idea) · [worked example](#worked-example) ·
[best strip of a row](#step-1-the-best-strip-of-a-row) · [joining](#step-2-from-n-strips-to-k) ·
[both directions](#step-3-rows-and-columns) · [cost](#cost) ·
[why it works](#why-it-works-well) · [where it fails](#where-it-fails) · [results](#results) ·
[variants tried](#variants-tried)

---

## The idea

Most methods **build**: they start from nothing and add rectangles. This one **reduces**: it
starts with many thin rectangles that follow the shape closely, and gives up as little as
possible each time it has to remove one.

```
for each direction (rows, then columns):
    strips = best range of columns of every row            # step 1: N strips
    while there are more than k strips:                    # step 2: N strips → k
        make the cheapest move:
            drop one strip, or
            join two neighbours into one rectangle
return the better of the two solutions                     # step 3
```

"Cheapest" is measured with the **gain** of a rectangle: module cells covered minus empty
cells covered (or their weights). For disjoint rectangles
`error = weight of the module − sum of the gains`, so losing the least gain is the same as
adding the least error.

---

## Worked example

The staircase of the main README (25 module cells) with **k = 2**, by rows. The three rows of
5 cells are identical, so compression merges them into one strip.

**Step 1.** One strip per row. Here they cover the shape exactly (total gain 25, error 0):

```
A  # # # # #     gain 15   (three equal rows)
B  # # # #       gain 4
C  # # #         gain 3
D  # #           gain 2
E  #             gain 1
```

**Step 2.** There are 5 strips and only 2 are allowed, so 3 moves are needed. Every possible
move, with the gain it loses:

| Move | Drop A | Drop B | Drop C | Drop D | Drop E | Join A+B | Join B+C | Join C+D | Join D+E |
|---|---|---|---|---|---|---|---|---|---|
| 1st | 15 | 4 | 3 | 2 | 1 | **1** | 1 | 1 | 1 |

Joining A and B covers one empty cell (the missing corner of B), so it loses 1. On ties a
join is preferred to a drop, and the first join wins. The next two moves are chosen in the
same way:

```
1st: join A + B        2nd: join C + D        3rd: join CD + E

A A A A A              A A A A A              A A A A A
A A A A A              A A A A A              A A A A A
A A A A A              A A A A A              A A A A A
A A A A a              A A A A a              A A A A a
C C C                  C C #                  C C #
D D                    C C                    C C
E                      E                      C c

strips: AB C D E       strips: AB CD E        strips: AB CDE
gain 24                gain 23                gain 22  →  error 25 − 22 = 3

capital letter = module cell covered · small letter = empty cell covered · # = left out
```

Look at the 2nd move. C has 3 cells and D has 2, so the rectangle that holds both has 3
columns and covers one empty cell. The columns are **chosen again** for the joined rows, and
2 columns are just as good (4 cells covered, one left out). The 3rd move loses 1 again,
although it covers an empty cell: E adds one cell and one hole, and the gain of E itself (1)
is lost.

The result, error 3, is the optimum for k = 2. Stopping one move earlier gives the solution
for k = 3 (error 2, also the optimum).

---

## Step 1: the best strip of a row

For one row, the best strip is the range of consecutive columns with the largest gain. This
is the classic *maximum subarray* problem, solved by **Kadane's method** in one pass.

Let `S[j]` be the gain of the first `j` cells of the row (running sum). The range `lo:hi` has
gain `S[hi] − S[lo]`, so for each `hi` the best start is the **lowest** `S` before it:

```
row              #   #   .   #   #   .   .
cell gain       +1  +1  −1  +1  +1  −1  −1
S            0   1   2   1   2   3   2   1
lowest before    0   0   0   0   0   0   0
difference       1   2   1   2   3   2   1     ← best: 3, columns 0:5
```

The best strip covers the hole in the middle: losing 1 there is worth it to take the two
cells on the right. Strips are always a single range, and rows without any module cell give
no strip.

The running sums of every row come from the `SummedAreaTable`, and numpy handles all the rows
at once (`best_ranges` in `rectapprox/ranges.py`, shared with `beam`).

---

## Step 2: from N strips to k

While there are more than `k` strips, every possible move is compared and the one that loses
the least gain is made:

| Move | What happens | Gain lost |
|---|---|---|
| **drop** strip `a` | its cells are left out | `gain(a)` |
| **join** neighbours `a`, `b` | one rectangle over the rows of both | `gain(a) + gain(b) − gain(joined)` |

Details that matter:

- **The columns are computed again at every join**, with Kadane's method on the joined rows
  seen as one band. The new range may be wider than both strips, narrower, or something in
  between. It is the best possible one for those rows, and this is what makes the method good
  (see [variants tried](#variants-tried)):

  ```
  row 0   # # # . #     strip: columns 0:3, gain 3
  row 1   # . # # #     strip: columns 2:5, gain 3
  joined: columns 0:5, gain 8 − 2 = 6  →  nothing is lost
  ```

- **Neighbours** are consecutive strips of the list. If a row between them was dropped, the
  joined rectangle spans it too.
- **No overlap is possible:** every strip has its own rows, and a join only merges the rows of
  two consecutive strips. There is nothing to check.
- **Ties:** a join is preferred to a drop. Once there are `k` strips or fewer, joins that lose
  nothing are still made, so the same error is reached with fewer rectangles.

---

## Step 3: rows and columns

A shape may be easy to stack in one direction and hard in the other, so steps 1 and 2 also
run on the transposed matrix and the solution with more gain is returned (on ties, the one
with fewer rectangles). The staircase above with k = 1 is an example: by rows the method ends
with error 7, by columns with error 6, the optimum.

---

## Cost

For an N × M matrix, in one direction:

| Part | Cost |
|---|---|
| summed-area table, best strip of every row | N·M |
| new ranges of columns: N − 1 at the start, at most 2 after each move, so fewer than 3·N, with M steps each | N·M |
| looking for the cheapest move: fewer than N times, N options | N² |

With both directions the total is O(N·M + N² + M²), which for matrices that are roughly
square is **O(N·M): proportional to the number of cells**. Time on a round shape that does
not compress (no two equal rows), k = 4:

| Matrix | `strips` | `beam` |
|---|---|---|
| 25 × 25 | 0.8 ms | 3.6 ms |
| 50 × 50 | 1.3 ms | 20 ms |
| 100 × 100 | 3.4 ms | 213 ms |
| 200 × 200 | 10 ms | – |
| 400 × 400 | 33 ms | – |
| 800 × 800 | 117 ms | – |

**Why the time does not grow with k.** Going from N strips to k takes about N − k moves, so a
larger k means *less* work. Methods that add rectangles one by one do the opposite.

---

## Why it works well

1. **It starts next to the shape.** When every row of the module is a single run of cells
   (true for 494 of the 604 synthetic samples), the strips cover it with no error at all. All
   the error comes from the moves, and each one is the cheapest available.
2. **Every rectangle is the best one for its rows**, because the columns are computed again at
   each join. Early choices about columns are never carried along.
3. **Stacking in one direction is usually enough.** The best possible stacked solution (found
   with a slower dynamic programme) is also the overall optimum in:

   | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 |
   |---|---|---|---|---|
   | 604 / 604 | 604 / 604 | 538 / 604 | 458 / 545 | 462 / 545 |

   For k ≤ 2 this is always true: a straight line separates any two disjoint rectangles, so
   they are stacked in one direction or the other.

Other properties:

- If every row is a single run, the error is 0 as soon as `k` reaches the number of groups of
  equal rows (the same for columns).
- The error never goes up with `k`: the solution for `k` is a later stage of the one for
  `k + 1`. One pass goes through the solutions for every `k`, although `solve` returns only
  one of them.

---

## Where it fails

**Shapes that need both directions.** All the rectangles are stacked, by rows or by columns,
never mixed. An E lying on its side needs one horizontal bar and three vertical ones:

```
the shape               guillotine, k = 4: error 0     strips, k = 4: error 2

# # # # # # # # # #     A A A A A A A A A A            A A # B B B C C D D
# # # # # # # # # #     A A A A A A A A A A            A A # B B B C C D D
# # . # # # . . # #     B B . C C C . . D D            A A . B B B . . D D
# # . # # # . . # #     B B . C C C . . D D            A A . B B B . . D D
# # . # # # . . # #     B B . C C C . . D D            A A . B B B . . D D
```

By columns, the top bar is broken into pieces and there are not enough rectangles for all of
them (`#` = left out). On the E samples with k = 4 the mean error is 6.4 %, while
`guillotine` covers them all without error.

It also happens in shapes made of rectangles glued at random (`kzero` samples, k = 4: 9.1 %
against 6.3 % for `guillotine`). Joining in a better order does not help: even the best
stacked solution has 9.0 % there.

**An early join can close the way to a better one.** Moves are never undone. In this block of
FloorSet-Prime with k = 1, the best rectangle is the two columns on the right, but the method
ends with the last one only (error 325 instead of 275, the only miss in 6,398 blocks):

```
. # #
# # #
. . #      (each cell stands for a block of equal cells)
```

In the worst synthetic samples the error is 12 to 14 points above the optimum (k = 3 to 5).
So when the optimum matters, use `guillotine` for k ≤ 3.

---

## Options

| Option | Default | Meaning |
|---|---|---|
| `compress` | `True` | run on the matrix with identical consecutive rows and columns merged (`rectapprox/compress.py`). It is faster, and each strip is a whole group of equal rows |

Weights are supported, as in every method: `solve(M, 4, weights=A, method="strips")`.

---

## Results

**Synthetic samples** (604; run [`results/Synthetic/`](../../../../results/Synthetic/)), mean
relative error · mean time:

| k | `strips` | `beam` | `chords` | `guillotine` | `strips` at the optimum |
|---|---|---|---|---|---|
| 1 | 26.9 % · 0.5 ms | 26.6 % · 1.2 ms | 32.8 % · 1.9 ms | 26.6 % · 0.3 ms | 490 / 604 |
| 2 | 13.0 % · 0.5 ms | 12.7 % · 1.8 ms | 16.4 % · 1.9 ms | 12.7 % · 1.4 ms | 456 / 604 |
| 3 | 7.3 % · 0.5 ms | 7.0 % · 2.4 ms | 8.7 % · 1.9 ms | 6.7 % · 5.1 ms | 412 / 604 |
| 4 | 4.5 % · 0.5 ms | 4.9 % · 2.7 ms | 5.1 % · 1.9 ms | 3.8 % · 34 ms | 424 / 545 |
| 5 | 3.1 % · 0.4 ms | 4.0 % · 2.8 ms | 3.3 % · 1.9 ms | 2.5 % · 54 ms | 446 / 545 |

(last column: out of the samples with a proven optimum.) The slowest sample takes 4 ms.
`guillotine` is optimal for k ≤ 3.

By group of samples, k = 4:

| Group | `strips` | `beam` | `chords` | `guillotine` |
|---|---|---|---|---|
| families (L, T, U, E, stairs…) | 1.3 % | 1.2 % | 1.1 % | 0.9 % |
| random | 6.0 % | 5.9 % | 5.9 % | 4.3 % |
| realistic (cut corners) | **5.6 %** | 6.3 % | 6.9 % | 5.2 % |

The advantage over `beam` comes from the realistic samples, whose staircase edges stack well.

**FloorSet-Prime** (6,398 blocks; run
[`results/FloorSet-Prime/`](../../../../results/FloorSet-Prime/)): the optimum in every block
for k = 2 and 3 and in all but one for k = 1, in 0.3 ms. These shapes are simple (61 % are
plain rectangles and none needs more than 3), so they say little about harder ones.

---

## Variants tried

Four ways of going from N strips to k, measured on the synthetic samples with a prototype:

| Variant | k = 3 | k = 4 | k = 5 | Time |
|---|---|---|---|---|
| keep the k best strips as they are | 21.7 % | 16.4 % | 13.0 % | 0.2 ms |
| join neighbours into the box that holds both | 8.6 % | 5.6 % | 3.8 % | 0.3 ms |
| **join neighbours and compute the columns again** (this method) | 7.3 % | 4.5 % | 3.1 % | 0.4 ms |
| best groups of consecutive rows, with a dynamic programme (N²·M) | 7.0 % | 4.5 % | 3.0 % | 1.1 ms |

- Joining is what makes the idea work, and computing the columns again removes about one more
  point of error.
- The last row is the best that stacking in one direction can do. It is barely better and no
  longer linear (a 200 × 200 round shape takes 150 ms instead of 10), so the next improvement
  has to come from **mixing directions**, not from joining better.

---

## Code

| File | Contents |
|---|---|
| `solver.py` | `strips` (step 3, both directions) and `_stack` (steps 1 and 2 for one direction) |
| `rectapprox/ranges.py` | `best_ranges` (every row at once) and `best_range` (one band): Kadane's method |
| `tests/test_strips.py` | known optima, joins that change the columns, weights, and never better than the exact solver |
