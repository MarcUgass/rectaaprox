# Synthetic samples

This folder contains the test instances (*samples*) used to develop and evaluate the
algorithm that approximates a floorplan module with at most *k* disjoint rectangles.

There are no real instances yet, so the samples are **synthetic**: they are generated
to look like the modules produced by an approximate floorplanner, plus some extra
shapes whose optimal solution is known in advance (useful as tests).

---

## 1. What a sample is

An approximate floorplanner splits the chip into pixels and assigns each pixel to a
module. A sample is **one module seen through its window** (its bounding box):

- `1` = pixel of the module,
- `0` = anything else (free space or pixels of other modules).

```
. # # # # # . . .        example module (9×9 window)
. # # # # # . . .
. # # # # . . . .        # = 1   . = 0
. # # # . . . . .
. # # . . . . . .
. # . . . . . . .
```

For now every pixel has the same weight, so the error of an approximation is simply
the number of misclassified pixels. The file format already supports a weight per
pixel for later.

### Rules every generated shape follows

1. **One piece:** the 1s are connected (up/down/left/right; touching only at a corner does not count).
2. **No holes:** every 0 can reach the outside of the window.
3. **Tight window:** the shape touches the four borders of the matrix.

The algorithm itself accepts any matrix (for example, with a margin of 0s around the
module); rule 3 only applies to generated samples.

---

## 2. `k_zero`: the difficulty of a shape

For every sample we compute `k_zero`, the **minimum number of disjoint rectangles that
cover the shape exactly**. With `k ≥ k_zero` the optimal error is 0; with `k < k_zero`
some error is unavoidable. It is computed exactly with the formula `k_zero = r − g + 1`
(reflex corners and non-crossing good chords), explained with examples in
[`../README.md`](../README.md#what-is-k_zero).

---

## 3. Shape families

| Family | Name | How it is built | `k_zero` | Purpose |
|---|---|---|---|---|
| Named shapes | `rect`, `L`, `T`, `Z`, `U`, `H`, `cross`, `E` | Rows and columns split into random pieces (bars, arms, gaps), then randomly rotated and mirrored | Known in advance | Tests |
| Stairs | `stairs3` … | Bands of rows with strictly increasing widths | Number of steps | Tests |
| Free shapes | `free1` … | Full window with *n* rectangular notches cut from the borders | Computed | Variety |
| Fixed `k_zero` | `kzero1` … | *k* touching, non-overlapping rectangles; kept only if exactly *k* rectangles are needed | Chosen in advance | Tests with a known optimum |
| **Cut corners** | `cut1` … `cut4` | Rectangle with 1–4 corners cut by a **diagonal of random slope**, then pixelated | Computed | **Realistic** |
| **Cut corners + notch** | `cutnotch1` … `cutnotch4` | Same, plus a rectangular notch | Computed | **Realistic** |

```
rect    L      T      U      cross    stairs3     cut1 (long diagonal)   cut4
###     #..    ###    #.#    .#.      #..         ######.                ..####..
###     ###    .#.    ###    ###      ##.         #####..                .######.
                             .#.      ###         ####...                ########
                                                  ###....                .######.
                                                  ##.....                ..####..
```

### Why the cut-corner shapes are the realistic ones

In an approximate floorplan, the border of a module depends on what it collides with:

- another flexible module → a **diagonal** frontier, which on a pixel grid becomes a **staircase**;
- a fixed block or the chip border → a **straight** edge, sometimes a rectangular **notch** around the block.

The `cut` shapes reproduce exactly this: each cut takes between 15 % and 85 % of the
two sides it touches, so diagonals have different slopes (gentle, 45°, steep), and two
cuts on the same side always leave at least 10 % of it untouched. `cutnotch` adds a
notch for a module wrapped around a fixed block. The example module in section 1 is
essentially a `cut1` with a long diagonal.

Since the same diagonal drawn on a finer grid has more, smaller steps, `k_zero` of these
shapes grows with the window size.

### Realism limits

| Limit | Value | Applies to |
|---|---|---|
| Minimum thickness of arms, bars, gaps and notches | 2 cells or 10 % of the side, whichever is larger | Named shapes, free, kzero |
| Minimum fill of the window | 50 % | Free, kzero, cut, cutnotch |

Stairs and cut shapes may have 1-cell steps: that is how a diagonal looks in pixels.

An earlier version also had a "noise" variant (random pixels flipped along the
border). It was removed because floorplanners do not produce salt-and-pepper borders
and it inflated `k_zero` by about 4×.

---

## 4. Size levels

Bigger windows can hold more and more complex shapes, so each level allows more notches
and higher `k_zero`:

| Level | Sides (rows, columns) | Free notches | `kzero` / stairs | Use |
|---|---|---|---|---|
| `mini` | 4–7 | 1–2 | up to 4 | Checking by hand and against an exact (MILP) solver |
| `small` | 8–15 | 1–4 | up to 6 | Typical module |
| `medium` | 16–31 | 1–6 | up to 8 | Detailed modules |
| `large` | 32–50 | 1–10 | up to 12 | Running-time measurements |

Rows and columns are drawn independently, so windows are not necessarily square
(aspect ratio at most 2:1). Every cut / cutnotch shape exists in every level.

---

## 5. The sample set

One sample is generated for every combination of level × shape × seed. By default there
are 3 seeds per combination, and 9 for the realistic cut / cutnotch shapes.

| Level | Samples |
|---|---|
| mini | 117 |
| small | 138 + 1 reference sample |
| medium | 156 |
| large | 192 |
| **Total** | **604** (288 of them cut / cutnotch) |

Generation is **reproducible**: the same shape, level and seed always produce exactly
the same matrix. Every sample is validated (rules, realism limits, `k_zero`) before
being written.

---

## 6. Files

```
samples/synthetic/
├── index.csv                     one row per sample (for filtering)
├── json/<name>.json              one complete sample per file (source of truth)
└── png/<level>/overview_s<seed>.png   overview sheets to inspect the shapes
```

- **Names:** `<shape>_<rows>x<cols>_<weights>_s<seed>`, e.g. `cut2_12x9_uniform_s7`.
  Reference samples (hand-made examples, not generated) have their own name and
  `shape = "reference"`.
- **JSON:** name, source (`synthetic` or `reference`), shape, level, size, weight mode,
  seed, `k_zero`, extra details (`meta`), the matrix `M` (rows from top to bottom) and the
  weights `A` (`null` = every pixel weighs 1). The format is shared by every data source
  (see `../README.md`).
- **index.csv:** the same fields without the matrices, plus the total weight of the
  module and of the window. It is rebuilt from the JSON files.
- **Overview sheets:** one image per level and seed with every shape of that level.
  Seeds 1–3 contain all shapes; seeds 4–9 only the cut / cutnotch shapes.

---

## 7. Regenerating

From the project root, with the virtual environment installed:

```bash
.venv/bin/python -m samplegen synthetic --clean             # all samples (about 5 s)
.venv/bin/python -m samplegen synthetic --copies 10 --clean # more seeds per combination
.venv/bin/python experiments/render_samples.py              # overview sheets
```

All tunable values (level sizes, number of seeds, realism limits, cut lengths) live in
`src/samplegen/config.py`.
