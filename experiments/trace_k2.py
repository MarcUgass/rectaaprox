"""Show step by step how the exact k = 2 solver works (notebooks, running best, cuts).

Usage (from the project root):

    .venv/bin/python experiments/trace_k2.py                                   # 4 x 3 example
    .venv/bin/python experiments/trace_k2.py --matrix "110,110,000,000,011"     # rows separated by commas
    .venv/bin/python experiments/trace_k2.py --sample samples/synthetic/json/reference_stairs.json

It repeats the steps of ``rectapprox.solvers.guillotine.k2`` and prints what is inside the
notebooks; the final solution is checked against ``exact_k2`` itself. (When the matrix has
fewer columns than rows, ``exact_k2`` works on the transpose because it is cheaper; the
trace always shows the matrix as given. The optimum is the same.)
"""

import argparse

import numpy as np

from rectapprox import evaluate
from rectapprox.sat import SummedAreaTable
from rectapprox.solvers import exact_k2
from rectapprox.solvers.guillotine.k2 import _ends, _Notebook, _starts

EXAMPLE = "110,110,011,011" #OTHER EXAMPLE (NO TOCHING)= "110,110,000,000,011" 


def fmt(rect) -> str:
    return f"M[{rect[0]}:{rect[1]}, {rect[2]}:{rect[3]}]"


def show_matrix(m: np.ndarray) -> None:
    print("matrix (rows from the top; '#' = 1):")
    for row in m:
        print("   " + " ".join("#" if v else "." for v in row))


def fill_notebooks(m: np.ndarray):
    """The pass of exact_k2, one band of rows at a time (the solver does all the bands that
    start at the same row together, with the same result)."""
    s = SummedAreaTable(m).table
    n_rows, n_cols = m.shape
    ends_row, starts_row = _Notebook(n_rows + 1), _Notebook(n_rows + 1)
    ends_col, starts_col = _Notebook(n_cols + 1), _Notebook(n_cols + 1)
    col_lines = np.arange(n_cols + 1)
    for r1 in range(n_rows):
        for r2 in range(r1 + 1, n_rows + 1):
            prefix = (s[r2] - s[r1])[None, :]  # one band: gain from column 0 to each line
            end_gain, end_c1 = _ends(prefix)  # running minimum from the left
            start_gain, start_c2 = _starts(prefix)  # running maximum from the right
            end_gain, end_c1, start_gain, start_c2 = end_gain[0], end_c1[0], start_gain[0], start_c2[0]
            c1 = int(np.argmax(start_gain))  # best rectangle of the band
            rect = np.array([r1, r2, c1, start_c2[c1]])
            ends_row.offer(np.array([r2]), start_gain[c1:c1 + 1], rect[None, :])
            starts_row.offer(np.array([r1]), start_gain[c1:c1 + 1], rect[None, :])
            ends_col.offer(col_lines, end_gain, np.column_stack(
                [np.full(n_cols + 1, r1), np.full(n_cols + 1, r2), end_c1, col_lines]))
            starts_col.offer(col_lines, start_gain, np.column_stack(
                [np.full(n_cols + 1, r1), np.full(n_cols + 1, r2), col_lines, start_c2]))
    return (ends_row, starts_row), (ends_col, starts_col)


def show_direction(name: str, ends: _Notebook, starts: _Notebook, before: str, after: str) -> None:
    n_lines = len(ends.gain) - 1
    print(f"\n=== {name} cuts ===")
    print("1) notebooks after the single pass (best rectangle EXACTLY at each line):")
    for i in range(n_lines + 1):
        e = f"{ends.gain[i]:5.1f}  {fmt(ends.rect[i])}" if ends.gain[i] > -np.inf else "    —"
        s = f"{starts.gain[i]:5.1f}  {fmt(starts.rect[i])}" if starts.gain[i] > -np.inf else "    —"
        print(f"   line {i}:  ends = {e:<24} starts = {s}")
    before_gain, before_rect = ends.running_best()
    after_gain, after_rect = starts.running_best(reverse=True)
    print(f"2) running best (max so far, not a sum): best entirely {before} / {after} each line")
    for i in range(1, n_lines):
        print(f"   line {i}:  {before} = {before_gain[i]:5.1f}  {fmt(before_rect[i]):<16}"
              f"  {after} = {after_gain[i]:5.1f}  {fmt(after_rect[i])}")
    print("3) each cut: read position L of both lists and add (a side with gain <= 0 stays empty)")
    for i in range(1, n_lines):
        g1, g2 = max(before_gain[i], 0.0), max(after_gain[i], 0.0)
        print(f"   cut at line {i}:  {g1:5.1f} + {g2:5.1f} = {g1 + g2:5.1f}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Trace the exact k = 2 solver step by step.")
    parser.add_argument("--matrix", default=EXAMPLE, help="rows of 0/1 separated by commas")
    parser.add_argument("--sample", help="a sample JSON file (overrides --matrix)")
    args = parser.parse_args(argv)
    if args.sample:
        from samplegen.io import read_sample
        m = read_sample(args.sample).M
    else:
        m = np.array([[ch == "1" for ch in row.strip()] for row in args.matrix.split(",")])

    show_matrix(m)
    (ends_row, starts_row), (ends_col, starts_col) = fill_notebooks(m)
    show_direction("horizontal", ends_row, starts_row, "above", "below")
    show_direction("vertical", ends_col, starts_col, "left", "right")

    rects = exact_k2(m)
    print(f"\nexact_k2 result: {[fmt((r.r1, r.r2, r.c1, r.c2)) for r in rects]}"
          f"  →  error {evaluate(m, rects).total}")


if __name__ == "__main__":
    main()
