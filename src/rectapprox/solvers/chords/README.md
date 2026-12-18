# Chord partition (`method="chords"`)

Cut the shape into its **fewest rectangles** with no error, then drop or merge pieces until
only `k` are left. It works for any `k` and takes about **1.9 ms** whatever the `k`.

Its strong point is a guarantee no other fast method gives: if the shape can be covered
exactly with `k` rectangles (`k ≥ k_zero`), the error is **0**. With a smaller `k` it is a
heuristic, and the further `k` is below `k_zero`, the weaker it gets.

```python
from rectapprox import solve, k_zero
rects = solve(M, k_zero(M), method="chords")    # exact cover, fewest rectangles
rects = solve(M, 4, method="chords")
```

Contents: [the idea](#the-idea) · [worked example](#worked-example) ·
[the partition](#step-1-the-partition) · [down to k](#step-2-down-to-k-pieces) ·
[cost](#cost) · [why it works](#why-it-works) · [where it fails](#where-it-fails) ·
[options](#options) · [results](#results) · [variants tried](#variants-tried)

---

## The idea

Like [`strips`](../strips/README.md), this method **reduces**: it starts from a solution with
too many rectangles and gives up as little as possible each time it removes one. The
difference is the starting point. `strips` takes one strip per row; this method takes the
smallest exact cover of the shape, with pieces that can lie in both directions.

```
pieces = the fewest rectangles that cover the shape exactly     # step 1: k_zero pieces
while there are more than k pieces:                             # step 2: k_zero → k
    make the cheapest move:
        drop one piece, or
        merge two pieces into the smallest rectangle holding both
return the pieces
```

"Cheapest" is measured with the **gain** of a rectangle: module cells covered minus empty
cells covered (or their weights). For disjoint rectangles
`error = weight of the module − sum of the gains`, so losing the least gain is the same as
adding the least error.

---

## Worked example

A shape with 25 module cells and **k = 2**.

**Step 1.** Three corners point into the shape, so three cuts give 4 pieces. They cover it
exactly (total gain 25, error 0):

```
# # # # # #          A A A A A A     gain 12
# # # # # #          A A A A A A
# # # # . .    →     B B B B . .     gain 8
# # # # . .          B B B B . .
# # . . . .          C C . . . .     gain 2
# # # . . .          D D D . . .     gain 3
```

**Step 2.** Only 2 pieces are allowed, so 2 moves are needed. Every possible move, with the
gain it loses (— = not allowed, the box would overlap another piece):

| Move | Drop A | Drop B | Drop C | Drop D | Merge A+B | Merge B+C | Merge C+D | A+C, A+D, B+D |
|---|---|---|---|---|---|---|---|---|
| 1st | 12 | 8 | 2 | 3 | 4 | 2 | **1** | — |

Merging C and D covers one empty cell, so it loses 1. The pieces are now A, B and CD:

| Move | Drop A | Drop B | Drop CD | Merge A+B | Merge B+CD | A+CD |
|---|---|---|---|---|---|---|
| 2nd | 12 | 8 | 4 | 4 | **2** | — |

```
1st: merge C + D       2nd: merge B + CD

A A A A A A            A A A A A A
A A A A A A            A A A A A A
B B B B . .            B B B B . .
B B B B . .            B B B B . .
C C c . . .            B B b b . .
C C C . . .            B B B b . .

gain 24                gain 22  →  error 25 − 22 = 3

capital letter = module cell covered · small letter = empty cell covered
```

The result, error 3 (three empty cells covered), is the optimum for k = 2. Note that the box
of B and CD only loses 2 more: the empty cell of C was already paid for in the first move.

---

## Step 1: the partition

*(`partition.py`)*

A **reflex corner** is a corner of the outline that points into the shape. A rectangle has
none, so every one of them must be removed by a cut. A cut normally removes one. But a
**good chord**, a straight segment inside the shape that joins two reflex corners, removes
**two at once**:

```
the shape        cutting from each corner      using the chords
                 (4 cuts, 5 pieces)            (2 chords, 3 pieces)
# . #            A . B                         A . B
# . #            A . B                         A . B
# # #            C C C                         A C B
# . #            D . E                         A . B
```

The H has 4 reflex corners, around its middle cell, and 2 good chords: the vertical lines on
each side of that cell. So the steps are:

1. **Draw as many good chords as possible**, with no two crossing or touching. Two horizontal
   chords never cross, nor do two vertical ones, so this is a problem on a graph with two
   sides, horizontal and vertical, joined where they cross. The largest choice comes from a
   maximum matching (König's theorem).
2. **From every other reflex corner, cut horizontally** until the cut reaches the outline or
   an earlier cut.

Every chord and every cut adds one piece. With `r` reflex corners and `g` chords, that gives
`1 + g + (r − 2g) = r − g + 1` rectangles, which is exactly `k_zero`, the minimum possible.
The formula is explained with more examples in
[`samples/README.md`](../../../../samples/README.md#what-is-k_zero).

Shapes with holes or several pieces skip the chords: they are still covered exactly, maybe
with more pieces than needed.

---

## Step 2: down to k pieces

*(`solver.py`)*

If `k ≥ k_zero` there is nothing to do and the partition is returned: error 0. Otherwise,
while there are more than `k` pieces, every possible move is compared and the one that loses
the least gain is made:

| Move | What happens | Gain lost |
|---|---|---|
| **drop** piece `a` | its cells are left out | `gain(a)` |
| **merge** `a` and `b` | the smallest rectangle holding both | `gain(a) + gain(b) − gain(box)` |

Details that matter:

- **Any two pieces can be merged**, not only neighbours, as long as the box overlaps no other
  piece. This check keeps the rectangles disjoint.
- **In the first moves, merging costs the empty cells of the box.** When nothing has been
  dropped yet, the box holds only the cells of the two pieces and empty cells.
- **Dropped cells can come back:** if a later box covers the place of a dropped piece, its
  cells count as covered again.
- **Ties:** a drop is preferred to a merge, and then the first merge found.

---

## Cost

For an N × M matrix and P = `k_zero` pieces:

| Part | Cost |
|---|---|
| chords, cuts and labelling the pieces | about P·N·M |
| each move: P²/2 pairs, each box checked against the other pieces | up to P³ |
| all the moves (P − k) | up to P⁴, in practice nearer to P³ |

So the time depends on **how complex the shape is**, more than on its size. A 400 × 400
L has only 2 pieces; a round shape has many. On a round shape that does not
compress (no two equal rows), k = 4:

| Matrix | `k_zero` | `chords` | `strips` |
|---|---|---|---|
| 25 × 25 | 19 | 4 ms | 0.7 ms |
| 50 × 50 | 37 | 22 ms | 1.8 ms |
| 100 × 100 | 75 | 210 ms | 3.6 ms |
| 200 × 200 | 149 | 2.4 s | 10 ms |

**The time hardly changes with k** (50 × 50: 21 ms for k = 1 and 20 ms for k = 20). The
partition is the same for every `k`, and the expensive moves are the first ones, when there
are many pieces.

---

## Why it works

1. **It starts without error**, and with the fewest pieces, so the fewest moves are needed.
   When `k` is close to `k_zero` there is little to lose.
2. **The pieces follow the shape in both directions.** The E below is the case where
   `strips` fails, because it needs a horizontal bar and three vertical ones. Here the
   partition *is* the solution:

   ```
   chords, k = 4: error 0     strips, k = 4: error 2

   A A A A A A A A A A        A A # B B B C C D D
   A A A A A A A A A A        A A # B B B C C D D
   B B . C C C . . D D        A A . B B B . . D D
   B B . C C C . . D D        A A . B B B . . D D
   B B . C C C . . D D        A A . B B B . . D D       # = left out
   ```

3. **A merge can cover a few empty cells to keep many module cells**, as the optimum does.

How far each method is from the optimum, on average, depending on how `k` compares with
`k_zero` (k = 1 to 5, earlier synthetic test shapes with a proven optimum; points of relative
error):

| `k / k_zero` | cases | `chords` | `strips` |
|---|---|---|---|
| up to 1/4 | 784 | 6.2 | **0.6** |
| 1/4 to 1/2 | 746 | 3.3 | **0.4** |
| 1/2 to 3/4 | 396 | 1.6 | **0.8** |
| 3/4 to 1 (not included) | 88 | **0.6** | 1.3 |
| 1 or more | 888 | **0** (always) | 0.3 |

So `chords` is the best fast method when `k` is close to `k_zero`, and the worst one when the
shape has many more pieces than `k`.

---

## Where it fails

**Pieces are never trimmed.** A move drops a whole piece or takes the box around two. It
cannot keep *part* of a piece, which is often what the optimum does:

```
k = 1      partition      chords: error 2     optimum: error 1

# # .      A A .          A A a               A A .
# # .      A A .          A A a               A A .
# # #      B B B          A A A               A A #
```

`strips` avoids this because it computes the columns again at every join.

**Merges can be blocked.** In a U with k = 2, the side bars cannot be merged with the bottom
one: each box would overlap the other side. The only options left lose 2 or more:

```
k = 2      partition      chords: error 2     optimum: error 1

# . #      A . B          # . A               A . B
# . #      A . B          # . A               A . B
# # #      C C C          B B B               A # B
```

**The partition is chosen before looking at k.** There may be several ways to cut a shape
into `k_zero` pieces, and the one used may be a bad start for a small `k`. The cuts that are
not chords are always horizontal, which is arbitrary. The worst synthetic case is a cross with
k = 1. The best rectangle is its horizontal bar, but the partition keeps the vertical one whole
and cuts the horizontal one in two, so the error is 166 cells instead of 56.

With k = 3 to 5, the worst samples are 12 to 16 points above the optimum.

---

## Options

| Option | Default | Meaning |
|---|---|---|
| `compress` | `True` | run on the matrix with identical consecutive rows and columns merged (`rectapprox/compress.py`): the same number of pieces, much faster |

Weights are supported, as in every method: `solve(M, 4, weights=A, method="chords")`.

## Results

On the earlier set of 604 synthetic test shapes (up to 50 × 50), mean relative error · mean
time:

| k | `chords` | `strips` | `guillotine` | `chords` at the optimum |
|---|---|---|---|---|
| 1 | 32.8 % · 1.9 ms | 26.9 % · 0.5 ms | 26.6 % · 0.3 ms | 208 / 604 |
| 2 | 16.4 % · 1.9 ms | 13.0 % · 0.5 ms | 12.7 % · 1.4 ms | 229 / 604 |
| 3 | 8.7 % · 1.9 ms | 7.3 % · 0.5 ms | 6.7 % · 5.1 ms | 308 / 604 |
| 4 | 5.1 % · 1.9 ms | 4.5 % · 0.5 ms | 3.8 % · 34 ms | 352 / 545 |
| 5 | 3.3 % · 1.9 ms | 3.1 % · 0.4 ms | 2.5 % · 54 ms | 395 / 545 |

(last column: out of the samples with a proven optimum.) The slowest samples took 24 to
30 ms. Shapes made of a few rectangles in both directions suit this method; shapes with
staircase edges, whose `k_zero` is far above `k`, do not. With `k ≥ k_zero` it always found
the cover without error, where `strips` missed it in 7 to 25 samples.

---

## Variants tried

| Variant | Result |
|---|---|
| keep the k pieces with the most gain, as they are | 13.4 % with k = 4, against 5.1 %. Removed: pieces without empty cells can only leave module cells out |
| also try groups of consecutive bands (dynamic programme) and keep the best | 0.1 to 0.9 points better, slower. Removed to keep the method simple |
| run also on the transposed matrix and keep the better result (measured, not implemented) | 4.8 % with k = 4 and 8.1 % with k = 3, for about twice the time; still behind `strips` |

---

## Code

| File | Contents |
|---|---|
| `partition.py` | `chord_partition` (step 1): chords, cuts and labelling |
| `solver.py` | `chords` and `_merge_or_drop` (step 2) |
| `rectapprox/kzero.py` | `good_chords` and `non_crossing_chords`, shared with `k_zero` |
| `tests/test_chords.py` | number of pieces, exact covers, the worked example above, weights, and never better than the exact solver |
