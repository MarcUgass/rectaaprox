# Samples

Test instances for the algorithm that approximates a floorplan module (a boolean
matrix) with at most *k* disjoint rectangles. Samples come from several **data
sources**; each one has its own folder with the same file format.

| Source | Folder | What it contains | Samples |
|---|---|---|---|
| Synthetic | [`synthetic/`](synthetic/README.md) | Shapes produced by our generator: test shapes with a known optimum and realistic staircase shapes, plus one hand-made reference sample | 604 |
| FloorSet-Prime | [`floorset/`](floorset/README.md) | Blocks of complete floorplans from the FloorSet-Prime test set (Intel Labs), converted to matrices. **Not stored in the repository: build them locally** (see its README) | 6,398 |

## Common format

Every source folder contains:

```
<source>/
├── README.md            how the samples of this source were obtained
├── index.csv            one row per sample (for filtering)
├── json/<name>.json     one complete sample per file (source of truth)
└── png/<level>/...      overview sheets to inspect the shapes
```

Each JSON file has the same fields:

| Field | Meaning |
|---|---|
| `name` | Unique name |
| `source` | `synthetic`, `reference` or the external dataset (`floorset`) |
| `shape` | Shape family (synthetic) or `block` (external datasets) |
| `level` | Size level: `mini` (4–7), `small` (8–15), `medium` (16–31), `large` (32–50) |
| `N`, `C` | Rows and columns of the matrix |
| `weight_mode` | How cell weights were built (`uniform` = every cell weighs 1) |
| `seed` | Random seed (synthetic only) |
| `k_zero` | Minimum number of disjoint rectangles that cover the shape exactly (see [What is `k_zero`?](#what-is-k_zero)) |
| `meta` | Source-specific details (e.g. the original polygon of a FloorSet block) |
| `M` | The matrix, rows from top to bottom: `1` = module cell, `0` = anything else |
| `A` | Cell weights (`null` = every cell weighs 1) |

Loading from Python:

```python
from samplegen.io import load_samples
samples = load_samples("samples/floorset", level="small")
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
the shape into rectangles) on all shape families and on hundreds of random shapes; they
always agree.

## Building the samples

```bash
.venv/bin/python -m samplegen synthetic --clean   # synthetic samples
.venv/bin/python -m samplegen floorset --clean    # FloorSet (needs the original files and PyTorch)
.venv/bin/python experiments/render_samples.py --samples samples/<source>   # overview sheets
```

New sources are added as a converter in `src/samplegen/sources/` that writes to
`samples/<source>/` with this format.
