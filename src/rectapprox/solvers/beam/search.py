"""Beam search: build the solution one rectangle at a time from a pool of candidates.

1. Candidates: the best rectangle of every band of rows and of every band of columns.
   Each one is the best of a different area of the matrix, so the pool is varied and
   contains the "pieces" a good multi-rectangle solution needs. (Taking instead the N
   rectangles with the largest gain was tried and discarded: they are near-copies of the
   same big rectangle and overlap each other.)
2. Beam: start from the empty solution; at each step add one more non-overlapping
   candidate to every partial solution and keep only the ``beam_width`` best ones.
   The best solution seen at any step is returned (ties: fewer rectangles).
3. Score used to rank the partial solutions (``score``):
   - ``"optimistic"`` (default): their gain plus the gain of the best candidate that can still be
     added (one step of lookahead). A partial solution that looks weak alone but leads to
     a very good pair is no longer pruned. For k = 2 this always finds the optimum; for
     k >= 3 it only looks one rectangle ahead, so it is still a heuristic.
   - ``"gain"``: only the gain they already have (the plain beam search).

It works for any k but, for k >= 3, does not guarantee the optimum. With
``beam_width=1`` and ``score="gain"`` it is a greedy search.
"""

import numpy as np

from rectapprox.compress import solve_compressed
from rectapprox.ranges import best_ranges
from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable

SCORES = ("gain", "optimistic")


def band_candidates(sat: SummedAreaTable) -> tuple[np.ndarray, np.ndarray]:
    """Best rectangle of every band of rows and of every band of columns (positive gain only)."""
    s = sat.table
    n_rows, n_cols = sat.shape
    found = {}
    if n_rows == 0 or n_cols == 0:
        return _sorted(found)
    # bands of rows r1:r2: best range of columns
    r1, r2 = np.triu_indices(n_rows + 1, k=1)
    for a, b, lo, hi, g in zip(r1, r2, *best_ranges(s[r2] - s[r1])):
        if g > 0:
            found[(int(a), int(b), int(lo), int(hi))] = g
    # bands of columns c1:c2: best range of rows
    c1, c2 = np.triu_indices(n_cols + 1, k=1)
    for a, b, lo, hi, g in zip(c1, c2, *best_ranges((s[:, c2] - s[:, c1]).T)):
        if g > 0:
            found[(int(lo), int(hi), int(a), int(b))] = g
    return _sorted(found)


def _sorted(found: dict) -> tuple[np.ndarray, np.ndarray]:
    if not found:
        return np.zeros((0, 4), dtype=int), np.zeros(0)
    keys = sorted(found, key=lambda b: -found[b])
    return np.array(keys), np.array([found[b] for b in keys])


def _disjoint_matrix(pool: np.ndarray) -> np.ndarray:
    """compatible[i, j] = True if candidates i and j do not overlap."""
    # small integers and in-place "or": much less memory to go through for big pools
    small = pool.astype(np.int16 if pool.max(initial=0) < 2**15 else np.int64)
    r1, r2, c1, c2 = (small[:, i] for i in range(4))
    apart = r2[:, None] <= r1[None, :]
    apart |= r2[None, :] <= r1[:, None]
    apart |= c2[:, None] <= c1[None, :]
    apart |= c2[None, :] <= c1[:, None]
    return apart


def beam_search(matrix, k: int, weights=None, beam_width: int = 10,
                score: str = "optimistic", compress: bool = True) -> list[Rectangle]:
    """Best set of at most ``k`` disjoint rectangles found by beam search.

    ``score="optimistic"`` (default) ranks the partial solutions by their gain plus the
    best candidate they can still take (exact for k = 2, one step of lookahead for
    k >= 3); ``score="gain"`` ranks them by their gain only. ``compress`` (default True):
    run on the matrix with identical consecutive rows and columns merged
    (``rectapprox.compress``): fewer and more varied candidates, so faster and usually
    better; ``compress=False`` searches the original matrix.
    """
    if compress:
        return solve_compressed(beam_search, matrix, k, weights, beam_width=beam_width,
                                score=score, compress=False)
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, got {score!r}")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")

    sat = SummedAreaTable(matrix, weights)
    pool, pool_gains = band_candidates(sat)
    if len(pool) == 0:
        return []
    compatible = _disjoint_matrix(pool)
    index = np.arange(len(pool))

    # a partial solution = sorted tuple of pool indices; candidates are added in increasing
    # index order so that each set is built only once
    states = [()]
    totals = {(): 0.0}
    best_state = ()
    for step in range(k):
        expansions = {}  # new partial solution -> score used to rank it
        look_ahead = score == "optimistic" and step < k - 1
        for chosen in states:
            allowed = np.ones(len(pool), dtype=bool)
            if chosen:
                allowed &= index > chosen[-1]
                allowed &= compatible[list(chosen)].all(axis=0)
            added = np.flatnonzero(allowed)
            if len(added) == 0:
                continue
            new_totals = totals[chosen] + pool_gains[added]
            ranking = new_totals
            if look_ahead:
                # candidates each new solution could still take (same rules as above);
                # the pool is sorted by gain, so the best of them is the first one
                still = allowed[None, :] & compatible[added] & (index[None, :] > added[:, None])
                first = still.argmax(axis=1)
                can = still[np.arange(len(added)), first]
                ranking = new_totals + np.where(can, np.maximum(pool_gains[first], 0.0), 0.0)
            for j, total, value in zip(added, new_totals, ranking):
                new = chosen + (int(j),)
                totals[new] = float(total)
                expansions[new] = float(value)
        if not expansions:
            break
        states = sorted(expansions, key=lambda s: -expansions[s])[:beam_width]
        best_new = max(expansions, key=lambda s: totals[s])
        if totals[best_new] > totals[best_state]:  # strictly better: ties keep fewer rectangles
            best_state = best_new
    return [Rectangle(*(int(v) for v in pool[i])) for i in best_state]
