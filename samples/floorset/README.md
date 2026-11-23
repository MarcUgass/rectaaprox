# FloorSet-Prime samples

Blocks taken from **FloorSet-Prime**, a public dataset of synthetic VLSI floorplans
by Intel Labs, converted to the matrix format of this project.

- Dataset: https://github.com/IntelLabs/FloorSet (data on Hugging Face: `IntelLabs/FloorSet`)
- Paper: *FloorSet – a VLSI Floorplanning Dataset with Design Constraints of Real-World SoCs*, ICCAD 2024 (arXiv:2405.05480)
- License of the data: CC BY 4.0. These samples are a derived work: the block shapes come from FloorSet; the conversion is ours.

## What was used

Only the **FloorSet-Prime test set** (100 floorplans, 21 to 120 blocks each, 7,050
blocks in total, 1.5 MB). Each floorplan is fully tiled by blocks, and every block is a
rectilinear polygon with integer vertex coordinates (chips of 150–220 units per side).
Connectivity, pins and placement constraints of the dataset are not used.

## Conversion

1. **Pixelate the whole floorplan** with 1 pixel = 1 unit. Since all coordinates are
   integers, this is exact. (A coarser pixel can be chosen with `--pixel`; then a pixel
   belongs to the block that contains its centre.)
2. **Cut each block's bounding box**: the block's pixels are `1`; pixels of the
   neighbouring blocks are `0`.
3. **Keep the block** if its window has between 4 and 50 cells per side (652 blocks were
   outside this range) and it is a single piece without holes.

The original polygon, floorplan and block number are stored in the `meta` field of
each JSON file, so the exact shape can be recovered.

## What the samples look like

| `k_zero` | Blocks | Typical shape |
|---|---|---|
| 1 | 3,924 (61 %) | rectangle |
| 2 | 2,212 (35 %) | L, Z, T |
| 3 | 262 (4 %) | U, 3-step staircase |

These are **final, clean rectilinear shapes** (at most 8 corners), not the pixelated,
staircase-like regions produced by an approximate floorplanner. With `k = 3` every block
can be represented without error, so this set is mainly useful as a realistic test set
with a known optimum (realistic proportions and neighbours around each block).

| Level | Blocks |
|---|---|
| mini | 62 |
| small | 940 |
| medium | 3,492 |
| large | 1,904 |

Names: `floorset_n<blocks>_f<file>_l<layout>_b<block>_p<pixel>`, e.g.
`floorset_n45_f1_l0_b012_p1` is block 12 of the 45-block floorplan at 1 unit per pixel.

## Building the samples locally

**Neither the original files nor the converted samples are stored in the repository**
(only this README). To build them, from the project root:

1. Download the FloorSet-Prime test set (`PrimeTensorDataTest.tar.gz`, 1.5 MB) and extract it
   into `data/raw/floorset/`:

   ```bash
   mkdir -p data/raw/floorset && cd data/raw/floorset
   curl -L -O https://huggingface.co/datasets/IntelLabs/FloorSet/resolve/main/PrimeTensorDataTest.tar.gz
   tar -xzf PrimeTensorDataTest.tar.gz && cd -
   ```

2. Install PyTorch (only needed to read the original files; the CPU build is enough) and
   convert (about 30 s):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m samplegen floorset --clean          # exact (1 unit per pixel)
.venv/bin/python -m samplegen floorset --pixel 2 --out samples/floorset_p2 --clean
.venv/bin/python experiments/render_samples.py --samples samples/floorset
```
