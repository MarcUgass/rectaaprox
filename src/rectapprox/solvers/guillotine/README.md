# Straight cuts (`method="guillotine"`, and `method="exact"` for k ≤ 3)

One method for every `k`, built on **guillotine cuts** (straight lines that cross the whole
region):

| k | Function | File | Optimal? |
|---|---|---|---|
| 1 | `kadane_k1` (default) or `exact_k1` (`k1_algorithm="brute"`) | `k1.py` | ✅ yes |
| 2 | `exact_k2`: one cut | `k2.py` | ✅ yes |
| 3 | `exact_k3`: two levels of cuts | `k3.py` | ✅ yes |
| ≥ 4 | `guillotine_table`: table over every region | `dp.py` | best solution that straight cuts can separate (can miss "pinwheels") |

```python
from rectapprox import solve
solve(M, 3, method="guillotine")   # optimal
solve(M, 3, method="exact")        # the same; "exact" refuses k >= 4
solve(M, 4, method="guillotine")   # best guillotine solution
```

`solver.py` chooses the function for each `k`. The sections below explain the exact solvers
(k ≤ 3) and then the table (k ≥ 4).

---

## Exact solvers (k ≤ 3)

They return the **optimal** solution: no other set of at most `k` disjoint rectangles has
a smaller error.

| File | Function | k | Cost on an N × C matrix | Time (50 × 50) |
|---|---|---|---|---|
| `k1.py` | `kadane_k1(matrix, weights=None)` (default) | 1 | N² row bands, one pass over the columns | ~1 ms |
| `k1.py` | `exact_k1(matrix, weights=None)` (reference) | 1 | N²·C² rectangles, one at a time | ~0.25 s |
| `k2.py` | `exact_k2(matrix, weights=None)` | 2 | N² row bands, one pass over the columns | ~7 ms |
| `k3.py` | `exact_k3(matrix, weights=None)` | 3 | N²·C + N·C² (bands of rows and of columns) | ~30 ms |

`kadane_k1` and `exact_k2` cost N²·C (pairs of rows × one pass over the columns), so a
matrix with **fewer columns than rows is solved transposed** (C²·N is smaller) and the
rectangles are transposed back. On elongated matrices this saves up to ~40 %; `exact_k3`
does not do it, because its cost N²·C + N·C² is already symmetric.

All of them use the **gain** of a rectangle (module weight covered minus empty weight covered),
read from a `SummedAreaTable` in 4 operations. For disjoint rectangles:

```
error = total weight of the module − sum of the gains of the rectangles
```

---

## k = 1: try every rectangle (`k1.py`)

The best single rectangle is the one with the largest gain. The solver simply tries all
of them (every top row, bottom row, left column and right column) and keeps the best.

```
for r1 < r2, c1 < c2:            # every rectangle M[r1:r2, c1:c2]
    g = gain(r1, r2, c1, c2)     # 4 look-ups in the summed-area table
    keep it if g is the best so far
```

- If no rectangle has a positive gain, it returns an empty list (impossible when the
  matrix has at least one 1).
- Ties are broken by the scanning order, so the result is always the same.

Example (L shape, error 1 whatever the choice):

```
1 0      left column  M[0:2, 0:1]: gain +2   ← best (first found)
1 1      bottom row   M[1:2, 0:2]: gain +2
         whole matrix M[0:2, 0:2]: gain +2   (3 ones − 1 zero)
```

### Faster: Kadane's method (`kadane_k1`)

Fix a band of rows `r1:r2` and let `P[c]` be the gain of its first `c` columns
(`P[0] = 0`, prefix sums). The gain of columns `c1:c2` is `P[c2] − P[c1]`, so the best
rectangle of the band **ending** at column `c2` starts where `P` is **lowest** before `c2`:

```
best ending at c2 = P[c2] − min(P[0], …, P[c2−1])
```

Going from left to right and remembering the lowest `P` seen so far (a *running minimum*)
gives it for every `c2` in a single pass: C steps per band instead of C² pairs of columns.
This is Kadane's algorithm for the *maximum subarray*, written with prefix sums.

```
band = one row:   +1  +1  −1  +1  +1  −1
P               0   1   2   1   2   3   2
lowest so far   0   0   0   0   0   0   0
P − lowest          1   2   1   2   3   2   → best: c2 = 5, starting at c1 = 0, gain 3
```

Both are exact and always reach the same gain (on ties they may pick different
rectangles). In `solve` the option `k1_algorithm` chooses one: `"kadane"` (the default) or
`"brute"`, kept as the reference that is easy to verify:
`solve(M, 1, method="exact", k1_algorithm="brute")`. On the synthetic samples Kadane takes
0.4 ms per sample on average against 83 ms for the brute force (3.5 ms against 730 ms at
most).

---

## k = 2: one guillotine cut (`k2.py`)

**Key fact:** two rectangles that do not overlap can always be separated by a straight
horizontal or vertical line (if their rows do not overlap, a horizontal line separates
them; otherwise their columns cannot overlap, and a vertical line does).

So the best pair is always: **one cut + the best rectangle entirely on each side**.

```
. . . . . . . . .
. # # # # # . . .     above the cut → best rectangle A = M[1:5, 1:6]
. # # # # # . . .
. # # # # # . . .
. # # # # . . . .
─────────────────── ← cut
. # # # . . . . .     below the cut → best rectangle B = M[5:8, 1:3]
. # # . . . . . .
. # . . . . . . .
. . . . . . . . .     error = 25 − (18 + 4) = 3   (the optimum)
```

### Why it is fast: the "notebooks"

Solving k = 1 again for every side of every cut would repeat the same work hundreds of
times. Instead, every rectangle is scored **once**, and its gain is written in four
notebooks:

| Notebook | Entry for each grid line `i` |
|---|---|
| ends at row line | best rectangle whose bottom edge is line `i` |
| starts at row line | best rectangle whose top edge is line `i` |
| ends at column line | best rectangle whose right edge is line `i` |
| starts at column line | best rectangle whose left edge is line `i` |

A running maximum over each notebook then gives, for every line, the best rectangle
**entirely above / below / left / right** of it:

```
best above line i+1 = max(best above line i, best rectangle ending exactly at line i+1)
```

and each cut is evaluated with one addition. The notebooks are filled with the same
trick as Kadane's method for k = 1 (one pass over the columns per band of rows, see below).

### Worked example (4 × 3)

```
             col 0   col 1   col 2
line 0   ──────────────────────────   top border
row 0         1       1       0
line 1   ──────────────────────────
row 1         1       1       0
line 2   ──────────────────────────
row 2         0       1       1
line 3   ──────────────────────────
row 3         0       1       1
line 4   ──────────────────────────   bottom border
```

**Lines** are the borders between rows (or columns). With Python-style bounds, a
rectangle `M[r1:r2, …]` has its top edge on line `r1` and its bottom edge on line `r2`.
A horizontal cut is one of the inner lines (1, 2 or 3). The best pair here is obvious:
the top-left block `M[0:2, 0:2]` and the bottom-right block `M[2:4, 1:3]` (error 0).

**1. One pass fills the notebooks.** Every rectangle is scored once; each notebook keeps,
for every line, the best rectangle meeting its condition (gain = ones − zeros covered):

| line | best rectangle **ending** exactly at this line | gain | best rectangle **starting** exactly at this line | gain |
|---|---|---|---|---|
| 0 | — | — | `M[0:2, 0:2]` | 4 |
| 1 | `M[0:1, 0:2]` | 2 | `M[1:4, 1:3]` | 4 |
| 2 | `M[0:2, 0:2]` | 4 | `M[2:4, 1:3]` | 4 |
| 3 | `M[0:3, 0:2]` | 4 | `M[3:4, 1:3]` | 2 |
| 4 | `M[0:4, 0:2]` | 4 | — | — |

(Several rectangles often share the best gain; the table shows the one the code keeps,
the first one found.)

**At this point nothing else has to be searched.** The notebooks are two lists indexed by
line number; the next steps only turn them into "best entirely above / below each line"
and then, for each cut at line `L`, simply read position `L` of both lists.

**2. Running maximum (not a sum).** For a cut at line `L`, any rectangle whose bottom edge
is on line `L` *or above* fits entirely above the cut. So "best above line `L`" is the
maximum of the "ending" entries of lines 1…`L`. Scanning the notebook downwards and
keeping the best value seen so far gives it for every cut at once. "Best below line `L`"
is the same with the "starting" notebook, scanned upwards (top edge on line `L` *or
below*):

```
line:                              1    2    3
ending exactly at the line:        2    4    4
best entirely ABOVE the line:      2    4    4      (max so far, top → bottom)

starting exactly at the line:      4    4    2
best entirely BELOW the line:      4    4    2      (max so far, bottom → top)
```

**3. Each cut is two look-ups and one addition** (the two rectangles are on different
sides, so they never overlap). In the code, `before_rect[L]` is the rectangle above the
cut and `after_rect[L]` the one below:

```
cut at line 1:  before_rect[1] = M[0:1, 0:2] (2)  +  after_rect[1] = M[2:4, 1:3] (4)  =  6
cut at line 2:  before_rect[2] = M[0:2, 0:2] (4)  +  after_rect[2] = M[2:4, 1:3] (4)  =  8  ← best
cut at line 3:  before_rect[3] = M[0:2, 0:2] (4)  +  after_rect[3] = M[3:4, 1:3] (2)  =  6
```

8 = every 1 covered → error 0.

Vertical cuts are handled in the same way with the two column notebooks, and the best
cut of either kind wins (compared with the best single rectangle too).

### How the notebooks are filled (one band of rows at a time)

For each pair of row lines `(r1, r2)` the code takes the **band** of rows between them and
looks at all its rectangles. With the band `r1 = 0, r2 = 2` (rows 0 and 1):

```
row 0:    +1  +1  −1        each cell: +1 if it is a 1, −1 if it is a 0
row 1:    +1  +1  −1
          ──────────
column:   +2  +2  −2        gain of each column inside the band

column line:   0   1   2   3
band:          0   2   4   2    running sum from the left (= s[r2] − s[r1] in the code)
```

A rectangle of this band between column lines `c1` and `c2` has gain
`band[c2] − band[c1]`. Writing that difference for every pair gives a table where each cell
is one rectangle (`·` = not a rectangle, since `c1 ≥ c2`):

```
gains[c1, c2]   c2=0  c2=1  c2=2  c2=3
c1 = 0           ·     2    [4]    2      [4] = columns 0–1: the top-left block
c1 = 1           ·     ·     2     0
c1 = 2           ·     ·     ·    −2
```

From this table:
- its **maximum** is the best rectangle of the band → offered to the row notebooks
  ("ends at line `r2`", "starts at line `r1`") and as the best single rectangle;
- the **maximum of each column** (fixed `c2`) is the best rectangle of the band ending at
  column line `c2` → offered to the "ends at column line" notebook;
- the **maximum of each row** (fixed `c1`) is the best one starting at column line `c1` →
  offered to the "starts at column line" notebook.

Repeating this for every band fills the four notebooks with the best rectangles of the
whole matrix.

**The code does not build this table** (C² cells per band). It gets the same maxima in one
pass over the columns, as Kadane's method does for k = 1:

```
column line:              0   1   2   3
band:                     0   2   4   2
lowest before (from left) ·   0   0   0      running minimum of band[0..c2−1]
best ENDING at c2         ·   2  [4]  2      band[c2] − lowest before   = max of each column
highest after (from right) 4   4   2   ·     running maximum of band[c1+1..3]
best STARTING at c1       4   2  −2   ·      highest after − band[c1]   = max of each row
```

The best rectangle of the band is the largest "best starting" value (4, columns 0–1).
All the bands that start at the same row are processed together with numpy. Cost: N²·C
instead of N²·C² (on the synthetic samples, 3.3 ms per sample on average instead of
24.8 ms, with exactly the same rectangles).

To see these steps on any matrix: `python experiments/trace_k2.py --matrix "110,110,000,000,011"`
(the two rectangles found there do not touch the cut line at all: the running maximum
also keeps rectangles that end or start further away from it).

### Details

- **Empty side:** if no rectangle on a side has a positive gain, that side gets none
  (the solution has a single rectangle).
- **Best single rectangle:** it is always considered too, because it may span the whole
  matrix, so that no cut leaves it on one side (e.g. a perfect rectangle).
- **Ties:** fewer rectangles win (a single rectangle is preferred to an equivalent pair);
  among equivalent pairs, the first one found.

---

## k = 3: two levels of cuts (`k3.py`)

**Key fact:** three disjoint rectangles can always be split by a straight line into a group
of 1 and a group of 2, without cutting any of them. Why:

- Every pair of disjoint rectangles is apart **in columns** (no shared column) or **in
  rows** (no shared row).
- If one rectangle is apart from both others in the same direction (say, in columns), a
  vertical line along one of its edges leaves one group on each side.
- Otherwise each rectangle would have one "columns" partner and one "rows" partner. With
  three rectangles the three pairs form a triangle, and the sides of a triangle cannot be
  coloured with two colours so that every corner touches both colours. Impossible.

The group of 2 is then split by a second cut (k = 2 fact). So the best three rectangles are:

```
first cut  →  1 rectangle on one side  +  the best PAIR on the other side
                                           (split by a second cut inside that side)
```

(With four rectangles this is no longer true: four rectangles in a "pinwheel" around a hole
cannot be split by any straight cut. This is why the trick stops at k = 3.)

### Which regions appear

After the first cut, the side with the pair is a **half-plane** (e.g. everything above line
`L`). Inside it the second cut is either horizontal or vertical:

```
first cut at L (horizontal), pair above it:

  second cut horizontal at h < L          second cut vertical at u
  ┌───────────────────────┐               ┌───────────┬───────────┐
  │   above h  (half)     │               │  top-left │ top-right │
  ├───────────────────────┤ h             │  corner   │  corner   │
  │   rows h..L (strip)   │               │           │           │
  ├═══════════════════════┤ L             ├═══════════╧═══════════┤ L
  │   1 rectangle below L │               │   1 rectangle below L │
  └───────────────────────┘               └───────────────────────┘
```

So only three kinds of regions are needed, all filled in advance:

| Table | Best rectangle with… | How it is filled |
|---|---|---|
| corners `TL[L, v]` (and `TR`, `BL`, `BR`) | `r2 ≤ L` and `c2 ≤ v` | the pass over row bands notes, for each pair (bottom line, right line), the best rectangle with exactly those edges (Kadane, as in k = 2); then a running maximum in both directions |
| strips `RS[h, L]` (and `CS` for columns) | rows inside `h … L` | best rectangle of every band of rows (and, on the transposed matrix, of every band of columns); then "a strip = its own band or a strip one line shorter" |
| half-planes (above / below / left / right of a line) | e.g. `r2 ≤ L` | a corner that reaches the border: above `L` = `TL[L, C]` |

### The search

```
for every first cut (horizontal or vertical line):
    1 rectangle on one side  (a half-plane, read from the tables)
  + the best pair on the other side:
        max( only 1 rectangle,
             every horizontal second cut:  half-plane + strip,
             every vertical second cut:    corner + corner )
keep the best (also against the best single rectangle); ties → fewer rectangles
```

A piece with gain ≤ 0 is left out, so solutions with 1 or 2 rectangles are considered too.
Cost: N²·C + N·C², the same order as k = 2 (on the synthetic samples about 28 ms per large
sample on average, 3 ms for the smallest ones; slower than k = 2 because of the Python loops
over the cuts).

---

## Option `compress` (default `True`): a smaller matrix, the same optimum

`method="guillotine"` (and `method="exact"`) first merges **identical consecutive rows**,
then identical consecutive columns (`rectapprox/compress.py`), solves the smaller matrix
with weights (each cell weighs as many original cells as it stands for) and stretches the
rectangles back:

```
original (8 × 7)        compressed (3 × 3)       weights
. . # # # # #           .  #  #                  4  2  8     ← rows 0–1 (2 rows)
. . # # # # #     →     #  #  #                  6  3 12     ← rows 2–4 (3 rows)
# # # # # # #           #  #  .                  6  3 12     ← rows 5–7 (3 rows)
# # # # # # #
# # # # # # #           columns:  0–1   2   3–6
# # # . . . .                     (2)  (1)  (4)
# # # . . . .
# # # . . . .
```

**Why the optimum is the same.** Suppose some rectangles have an edge on the line between
two identical rows. Moving all the edges on that line one row up changes the total gain by
some amount `+D`; moving them one row down changes it by `−D` (up to a positive factor),
because both rows contribute exactly the same gains. One of the two moves does not lose
gain, and it creates no overlap: the rectangles that cross the line keep their columns,
and a rectangle one row high may disappear (which leaves at most k rectangles). Repeating
this, some optimal solution never cuts between identical rows, and that solution also
exists in the compressed matrix. The same holds for columns.

For now it only merges rows and columns when there are no weights or all weights are
equal; with different weights the matrix is solved as it is. `compress=False` solves the
original matrix (same optimum, slower). On the synthetic samples compression makes the
exact solvers about 3× faster (k = 3: 17.7 → 6.0 ms on average, measured in the same run), and 12× on FloorSet-Prime,
whose shapes have many repeated rows and columns; its time then depends on how many
**different** rows and columns the shape has, not on the size of the matrix.

---

## How we know they are exact

`tests/test_solvers.py`, `tests/test_exact_k2.py`, `tests/test_exact_k3.py` and
`tests/test_guillotine.py` compare the
solvers with independent judges, on random matrices with and without weights:

- k = 1 and k = 2: a brute force that measures every rectangle / every disjoint pair with
  `evaluate`;
- k = 3: a brute force over every set of up to three disjoint rectangles (small matrices),
  and a simple version of the idea (for every first cut, `exact_k2` on one side and k = 1 on
  the other, solving each side again) on larger ones.

They must always reach the same error. On the reference staircase sample the optimal errors
are 6 (k = 1), 3 (k = 2) and 2 (k = 3). With k = 3 every synthetic sample that can be covered
by three rectangles (`k_zero ≤ 3`) is covered exactly.

---

## k ≥ 4: the best guillotine solution (`dp.py`)


A set of disjoint rectangles is *guillotine* if a straight cut (a whole row or column line
of the region) leaves some of them on one side and the rest on the other without crossing
any, and each side can be cut again the same way.

- **k ≤ 3:** every set of disjoint rectangles is guillotine (this is what the exact solvers
  for k = 2 and 3 use), so the method is **exact** there.
- **k ≥ 4:** a *pinwheel* (four rectangles turning around a centre) is not guillotine:

  ```
  # # # # . . .
  # # # # B B .
  # # # # B B .      A = top-left, B = right, C = bottom, D = left:
  . D D . B B .      every straight line crosses one of them
  . D D C C C C
  . D D C C C C
  . D D . . . .
  ```

  The method then gives the best guillotine solution, which can be worse than the optimum.

### How the table is filled (`dp.py`)

Tables over every region `[r1:r2, c1:c2]` of the (compressed) matrix:

- `best[1][region]`: best single rectangle inside the region (or nothing), from the
  rectangle itself and the regions one row or column smaller;
- `best[j][region] = max(best[j-1][region],` over every cut of the region and every split
  `a + b = j`: `best[a][one side] + best[b][other side])`.

The rectangles are recovered by following the choices back from the whole matrix. Values
are `(k + 1)·gain − rectangles` when the gains are integers, so on ties the solution with
fewer rectangles wins, as in the other methods.

Cost: about k²·N²·C²·(N + C)/6 operations and k + 2 tables of (N + 1)²·(C + 1)² numbers,
so it relies on the compression (`compress=True`, the default). For k ≤ 3 the table gives
exactly the same result as the dedicated solvers (checked on every synthetic sample) and is
faster on small compressed matrices, but up to ~10× slower on large ones, so
`method="guillotine"` only uses it from k = 4.

### Results for k ≥ 4

604 synthetic samples; run [`results/Synthetic/`](../../../../results/Synthetic/). The optimum
is known (proven by a MILP) in 545 of them:

| k | Mean error | At the optimum | Median time | Mean time | Slowest |
|---|---|---|---|---|---|
| 4 | 3.8 % | 545 / 545 | 0.8 ms | 34 ms | 1.0 s |
| 5 | 2.5 % | 539 / 545 | 1.1 ms | 54 ms | 1.7 s |

So it is nearly always optimal, and the few misses are pinwheels. It is only slow on large
shapes with many different rows and columns; [`strips`](../strips/README.md) takes about
0.5 ms on average there, with 4.5 % and 3.1 % of error.
