"""Exact solver for k = 2 (guillotine cut).

Two disjoint rectangles can always be separated by a straight horizontal or vertical
line. So the best pair is: for some cut, the best rectangle entirely on one side plus
the best rectangle entirely on the other side.

Instead of solving k = 1 again for every side, the best rectangles are noted in four
"notebooks": the best rectangle *ending* at each row line and column line, and the best
rectangle *starting* at each one. Running maxima over those notebooks give, for every
cut, the best rectangle above / below / left / right of it.

The notebooks are filled band by band (every pair of rows), with Kadane's trick: for a
band, the best rectangle ending at each column line comes from a running minimum of the
prefix sums, and the best one starting at each column line from a running maximum taken
from the right. One pass over the columns per band (N^2 C in total), and all the bands
that start at the same row are processed at once with numpy.

The best single rectangle is also considered (it may span the whole matrix, so that no
cut leaves it on one side). Ties are resolved in favour of fewer rectangles.
"""

import numpy as np

from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable


class _Notebook:
    """Best gain (and its rectangle) for each grid line."""

    def __init__(self, size: int):
        self.gain = np.full(size, -np.inf)
        self.rect = np.zeros((size, 4), dtype=int)  # r1, r2, c1, c2

    def offer(self, lines, gains, rects) -> None:
        """Keep, line by line, the candidates that beat the current best."""
        better = gains > self.gain[lines]
        self.gain[lines[better]] = gains[better]
        self.rect[lines[better]] = rects[better]

    def running_best(self, reverse: bool = False):
        """For each line, the best entry at this line or before it (after it if reverse)."""
        order = range(len(self.gain) - 1, -1, -1) if reverse else range(len(self.gain))
        best_gain = np.full(len(self.gain), -np.inf)
        best_rect = np.zeros_like(self.rect)
        current_gain, current_rect = -np.inf, self.rect[0]
        for i in order:
            if self.gain[i] > current_gain:
                current_gain, current_rect = self.gain[i], self.rect[i]
            best_gain[i], best_rect[i] = current_gain, current_rect
        return best_gain, best_rect


def _side(gain: float, rect) -> tuple[float, list[Rectangle]]:
    """A side of a cut: its best rectangle, or nothing if no rectangle has positive gain."""
    if gain > 0:
        return gain, [Rectangle(*(int(v) for v in rect))]
    return 0.0, []


def _ends(prefix):
    """Best rectangle of each band ending at each column line c2, and where it starts.

    ``prefix[b, c]`` = gain of the first c columns of band b. The best start for an end
    c2 is where the prefix is lowest before c2 (leftmost on ties):
    ``gain = prefix[c2] - min(prefix[0..c2-1])``; -inf for c2 = 0 (no column before).
    """
    n_bands, n_lines = prefix.shape
    lines = np.arange(n_lines)
    lowest = np.minimum.accumulate(prefix, axis=1)  # min(prefix[0..j])
    lowest_before = np.hstack([np.full((n_bands, 1), np.inf), lowest[:, :-1]])  # min(prefix[0..j-1])
    gains = prefix - lowest_before
    new_low = prefix < lowest_before  # strictly lower than everything before: keeps the leftmost
    where_lowest = np.maximum.accumulate(np.where(new_low, lines, 0), axis=1)  # argmin prefix[0..j]
    starts = np.hstack([np.zeros((n_bands, 1), dtype=int), where_lowest[:, :-1]])
    return gains, starts


def _starts(prefix):
    """Best rectangle of each band starting at each column line c1, and where it ends.

    The best end for a start c1 is where the prefix is highest after c1 (leftmost on
    ties): ``gain = max(prefix[c1+1..C]) - prefix[c1]``; -inf for c1 = C.
    """
    n_bands, n_lines = prefix.shape
    last = n_lines - 1
    backwards = prefix[:, ::-1]  # position j here = column line last - j
    highest = np.maximum.accumulate(backwards, axis=1)  # max(prefix[last-j..last])
    # backwards[j] reaches the running maximum: the latest such j is the leftmost maximum
    reached = backwards >= highest
    where_highest = np.maximum.accumulate(np.where(reached, np.arange(n_lines), 0), axis=1)
    highest_from = highest[:, ::-1]  # max(prefix[c..last])
    argmax_from = (last - where_highest)[:, ::-1]  # leftmost argmax of prefix[c..last]
    highest_after = np.hstack([highest_from[:, 1:], np.full((n_bands, 1), -np.inf)])
    ends = np.hstack([argmax_from[:, 1:], np.zeros((n_bands, 1), dtype=int)])
    return highest_after - prefix, ends


def exact_k2(matrix, weights=None) -> list[Rectangle]:
    """Best set of at most 2 disjoint rectangles (fewest rectangles on ties).

    The pass over the bands of rows costs N^2 C, so a matrix with fewer columns than rows
    is solved transposed and the rectangles are transposed back.
    """
    m = np.asarray(matrix)
    if m.ndim == 2 and m.shape[1] < m.shape[0]:  # fewer columns than rows: cheaper transposed
        w = None if weights is None else np.asarray(weights).T
        return [r.transposed() for r in exact_k2(m.T, w)]
    sat = SummedAreaTable(m, weights)
    s = sat.table
    n_rows, n_cols = sat.shape

    ends_row, starts_row = _Notebook(n_rows + 1), _Notebook(n_rows + 1)
    ends_col, starts_col = _Notebook(n_cols + 1), _Notebook(n_cols + 1)
    col_lines = np.arange(n_cols + 1)
    best_single, best_single_rect = 0.0, None

    for r1 in range(n_rows):
        # all the bands r1:r2 at once; band b = rows r1 .. r1 + b, i.e. r2 = r1 + 1 + b
        prefix = s[r1 + 1:] - s[r1]  # prefix[b, c] = gain of the band from column 0 to line c
        n_bands = len(prefix)
        bands = np.arange(n_bands)
        r2s = r1 + 1 + bands
        end_gain, end_c1 = _ends(prefix)
        start_gain, start_c2 = _starts(prefix)

        # best rectangle of each band (leftmost start, then leftmost end, on ties)
        c1 = start_gain.argmax(axis=1)
        top = start_gain[bands, c1]
        rects = np.column_stack([np.full(n_bands, r1), r2s, c1, start_c2[bands, c1]])
        ends_row.offer(r2s, top, rects)  # each band ends at its own row line
        b = int(np.argmax(top))  # all the bands start at row line r1: offer the best one
        starts_row.offer(np.array([r1]), top[b:b + 1], rects[b:b + 1])
        if top[b] > best_single:
            best_single, best_single_rect = top[b], rects[b]

        # every column line: the best band ending / starting there (first band on ties)
        b = end_gain.argmax(axis=0)
        ends_col.offer(col_lines, end_gain[b, col_lines], np.column_stack(
            [np.full(n_cols + 1, r1), r1 + 1 + b, end_c1[b, col_lines], col_lines]))
        b = start_gain.argmax(axis=0)
        starts_col.offer(col_lines, start_gain[b, col_lines], np.column_stack(
            [np.full(n_cols + 1, r1), r1 + 1 + b, col_lines, start_c2[b, col_lines]]))

    # candidates: (total gain, number of rectangles, rectangles); the first best wins
    candidates = [(best_single, 0 if best_single_rect is None else 1,
                   [] if best_single_rect is None else [Rectangle(*(int(v) for v in best_single_rect))])]
    for ends, starts, n_lines in ((ends_row, starts_row, n_rows), (ends_col, starts_col, n_cols)):
        before_gain, before_rect = ends.running_best()
        after_gain, after_rect = starts.running_best(reverse=True)
        for line in range(1, n_lines):
            g1, r_before = _side(before_gain[line], before_rect[line])
            g2, r_after = _side(after_gain[line], after_rect[line])
            rects = r_before + r_after
            candidates.append((g1 + g2, len(rects), rects))

    best = candidates[0]
    for cand in candidates[1:]:
        if cand[0] > best[0] or (cand[0] == best[0] and cand[1] < best[1]):
            best = cand
    return best[2]
