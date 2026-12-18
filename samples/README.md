# Samples

Test instances for the algorithm that approximates a floorplan module (a boolean
matrix) with at most *k* disjoint rectangles. Samples can come from several **data
sources**; each one has its own folder with the same file format.

A new set of instances, closer to real floorplans, is in preparation; until then this folder
only describes the format. A hand-made reference instance is available in Python:
`samplegen.reference.reference_stairs()` (9 × 9 staircase, `k_zero = 5`).

## Common format

Every source folder contains:

```
<source>/
├── README.md            how the samples of this source were obtained
├── index.csv            one row per sample (for filtering)
└── json/<name>.json     one complete sample per file (source of truth)
```

Each JSON file has the same fields:

| Field | Meaning |
|---|---|
| `name` | Unique name |
| `source` | Where the sample comes from (`synthetic`, `reference`, an external dataset…) |
| `shape` | Shape family, or any label the source uses |
| `level` | Size level (a label used to group results) |
| `N`, `C` | Rows and columns of the matrix |
| `weight_mode` | How cell weights were built (`uniform` = every cell weighs 1) |
| `seed` | Random seed (synthetic only) |
| `k_zero` | Minimum number of disjoint rectangles that cover the shape exactly (see [What is `k_zero`?](#what-is-k_zero)) |
| `meta` | Source-specific details |
| `M` | The matrix, rows from top to bottom: `1` = module cell, `0` = anything else |
| `A` | Cell weights (`null` = every cell weighs 1) |

Loading from Python:

```python
from samplegen.io import load_samples, write_index, write_sample
write_sample(sample, "samples/<source>")      # json/<name>.json
write_index("samples/<source>")               # rebuild index.csv
samples = load_samples("samples/<source>", level="small")   # filters on index.csv columns
samples[0].M   # numpy boolean matrix
```

## What is `k_zero`?

Every sample stores `k_zero`: the **minimum number of disjoint rectangles that cover the
shape exactly** (with no error at all). It measures how hard a shape is:

- with `k ≥ k_zero` the optimal error is 0, so an exact algorithm must find a perfect cover;
- with `k < k_zero` some error is unavoidable, and the question is how small it can be.

### The formula

For a rectilinear polygon without holes there is a classic exact result:

```
k_zero = r − g + 1
```

- `r` = number of **reflex corners**: corners of the outline that point *into* the shape.
- A **good chord** is a straight horizontal or vertical segment that runs *inside* the
  shape and joins two reflex corners.
- `g` = maximum number of good chords that can be drawn **without crossing each other**
  (not even at an end point).

Intuition: every reflex corner forces a cut when the shape is split into rectangles.
Usually one cut removes one reflex corner, but a good chord removes **two at once**. The
more non-crossing good chords, the fewer rectangles are needed.

```
L shape        r = 1, g = 0  →  k_zero = 2        T shape        r = 2, g = 1  →  k_zero = 2
# . .                                             # # #          the chord under the bar
# # #                                             . # .          joins both reflex corners

U shape        r = 2, g = 0  →  k_zero = 3        cross          r = 4, g = 2  →  k_zero = 3
# . #          the two reflex corners can only    . # .          4 good chords, but each horizontal
# # #          be joined through the outside      # # #          one crosses both vertical ones
                                                  . # .
```

### How it is computed (`src/rectapprox/kzero.py`)

1. **Classify every grid point.** At each point where grid lines cross, count how many of
   the 4 surrounding cells belong to the shape: 4 = inside, **3 = reflex corner**,
   2 = straight edge, 1 = convex corner.
2. **Find good chords.** From each reflex corner, walk along the grid line that points
   into the shape. Keep walking while both cells on either side of the path belong to the
   shape. If the walk reaches another reflex corner, that segment is a good chord; if it
   reaches any other boundary point, there is no chord.
3. **Count non-crossing chords.** Horizontal chords never cross each other, nor do
   vertical ones; only horizontal–vertical pairs can cross. This is a bipartite graph,
   and by König's theorem the maximum number of non-crossing chords is
   `horizontal + vertical − maximum matching`.
4. **Result:** `r − g + 1`.

The tests compare the formula with a brute-force search (trying every way of splitting
the shape into rectangles) on hand-checked shapes and on a hundred random shapes; they
always agree.

## Checking a sample

`samplegen.validate.validate_sample(sample)` raises an error if the matrix or the weights are
not valid, the module is not a single piece without holes, or the stored `k_zero` is wrong.
