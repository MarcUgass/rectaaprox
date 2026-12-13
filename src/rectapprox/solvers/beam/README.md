# Beam search (`method="beam"`)

A heuristic for any `k`: build the solution one rectangle at a time, keeping only the
`beam_width` best partial solutions at each step.

```
beam = [ empty solution ]
repeat k times:
    for every solution in the beam:
        for every candidate that does not overlap it:
            new solution = solution + candidate          (gains add up: no overlap)
    beam = the beam_width best new solutions               ← pruning
return the best solution seen at any step (ties: fewer rectangles)
```

With `beam_width=1` and `score="gain"` it is a greedy search; a wider beam keeps alternatives open, so a
first choice that looks good but blocks a better pair can still be avoided.

Small example with `beam_width = 2` (made-up gains; A overlaps B and C):

```
step 1:  {A}=19  {B}=15  {C}=7  {D}=4    → beam = {A}, {B}
step 2:  {A,D}=23  {B,C}=22  {B,D}=19     → beam = {A,D}, {B,C}     best so far: {A,D}
```

## Candidates: the best rectangle of every band

The beam only combines rectangles from a **pool of candidates**, so the choice of pool
decides how good it can be. The pool is the **best rectangle of every band of rows and of
every band of columns** (about N²/2 + C²/2 candidates: 71 in a 9 × 9 matrix, ~2,500 in
50 × 50). Each one is the best of a different area, so the pool is varied and contains the
pieces of good multi-rectangle solutions; for instance, "the best rectangle of rows 1–4" and
"the best rectangle of rows 5–7" are exactly the two pieces of the optimal pair of the
staircase.

```
band rows 1–4 → ┌─────────┐
                │    A    │
                └─────────┘
band rows 5–7 → ┌───┐            different areas → pieces that fit together
                │ B │
                └───┘
```

The natural alternative, **the N rectangles with the largest gain**, was tried and
discarded: they are almost always near-copies of the same big rectangle (one row less, one
column more…), all overlapping each other, while the small pieces a good solution needs are
far down the ranking (in the staircase sample, a piece of the optimal pair ranks 406th of
2,025). With the 200 best rectangles the mean error was 23.3 % (k = 2) and 22.2 % (k = 3).

## Score: `"optimistic"` (default) vs `"gain"`

The beam also needs a **score** to decide which partial solutions to keep.

In the benchmark and its charts (variants in `experiments/variants.py`) the two scores
appear under these names:

| Variant name | `score` | Ranks a partial solution by |
|---|---|---|
| `beam` | `"optimistic"` (default) | its gain + the best candidate it can still take |
| `beam-plain` | `"gain"` | its gain only (the plain beam search) |

Both use the same candidates, `beam_width=10` and `compress=True`; only the score differs.

**`"gain"`** — the gain the partial solution already has (the plain beam search). Simple, but it judges a partial
solution by what it is, not by what it can become. In a Z made of two bars, the 10 best
candidates are near-copies of the big rectangle covering both bars; the bottom bar alone
ranks 20th, so with `beam_width=10` it is pruned at step 1 and the perfect pair is lost.
A wider beam does not fix it in general: the bigger the matrix, the more near-copies
(in a 47 × 36 Z the needed piece ranks 330th).

**`"optimistic"`** — the gain it already has **plus the gain of the best candidate it can
still take** (one step of lookahead, following the same rules as the beam: no overlap, and
only candidates after the last one, so each set is built once).

```
            gain   + best candidate it can still take   = optimistic score
{big}        78    +   8 (the right end of the top bar)  =  86
{bottom}     66    +  36 (the top bar)                  = 102   ← now kept
```

- **k = 2:** it **always finds the optimum** (the same error as `method="exact"`). The
  optimal pair is always in the pool, because each piece is the best rectangle of its side
  of a straight cut, and therefore of its band. The optimistic score of its first piece is
  the best possible score, so that piece is never pruned.
- **k ≥ 3:** it only looks one rectangle ahead, so it is still a heuristic, but a much
  better one (see the results below).
- It costs a bit more time: for every new partial solution it searches the candidates
  that still fit (one numpy operation per expanded solution).

## Options

| Option | Default | Meaning |
|---|---|---|
| `beam_width` | 10 | partial solutions kept at each step |
| `score` | `"optimistic"` | how partial solutions are ranked: `"optimistic"` or `"gain"` |
| `compress` | `True` | run on the matrix with identical consecutive rows and columns merged (`rectapprox/compress.py`): fewer and more varied candidates, so faster and usually better. With k = 3 on the synthetic samples: 25.7 → 4.3 ms, 7.31 % → 7.05 % (better in 57 samples, worse in 4) |

```python
solve(M, 3, method="beam")                                  # defaults
solve(M, 3, method="beam", beam_width=20)
solve(M, 3, method="beam", score="gain")                     # plain beam search
solve(M, 3, method="beam", compress=False)                   # on the original matrix
```

## How the time is kept low

Three details, which do not change the result (checked on the 604 synthetic samples, k = 1..5,
both scores):

- **Best rectangle of a band in one pass.** With the running sums of a band, the gain of the
  range `lo:hi` is `sum[hi] − sum[lo]`. For each `lo` the best `hi` is where the running sum is
  largest to its right, and "largest to the right" is computed for every position in one pass
  from the right. So a band costs C steps instead of trying the C²/2 pairs, and all bands are
  done at once with numpy.
- **Table of compatible candidates** (do they overlap?) built with small integers and
  in-place operations: the same comparisons, much less memory to go through.
- **Look-ahead:** the candidates are sorted by gain, so the best one a partial solution can
  still take is simply the first one allowed (no need to look at all of them).

Mean time per run on the synthetic samples (k = 1..5): 3.7 → 2.2 ms; on the 65 samples with
more than 500 candidates, k = 3: 34 → 16 ms on average, at most 101 → 42 ms.

## Results

604 synthetic samples on the compressed matrix (the default), mean relative error · mean time;
run [`results/Synthetic/`](../../../../results/Synthetic/). The last column counts the samples
where beam reaches the proven optimum.

| k | `beam` | `strips` | `guillotine` | beam at the optimum |
|---|---|---|---|---|
| 1 | 26.6 % · 1.2 ms | 26.9 % · 0.5 ms | 26.6 % · 0.3 ms | 604 / 604 |
| 2 | 12.7 % · 1.8 ms | 13.0 % · 0.5 ms | 12.7 % · 1.4 ms | 604 / 604 |
| 3 | 7.0 % · 2.4 ms | 7.3 % · 0.5 ms | 6.7 % · 5.1 ms | 483 / 604 |
| 4 | 4.9 % · 2.7 ms | 4.5 % · 0.5 ms | 3.8 % · 34 ms | 367 / 545 |
| 5 | 4.0 % · 2.8 ms | 3.1 % · 0.4 ms | 2.5 % · 54 ms | 329 / 545 |

- **k = 1, 2:** always optimal.
- **k = 3:** close to the optimum, in half the time of `guillotine` (which is optimal).
- **k ≥ 4:** a needed piece may be pruned in an intermediate step, and it gets worse as k
  grows. [`strips`](../strips/README.md) has a lower mean error there and is faster.
- A shape that can be covered exactly (`k ≥ k_zero`) is not always covered without error: beam
  misses 4 samples with k = 3, 33 with k = 4 and 50 with k = 5.

With `score="gain"` (`beam-plain`) the error is 8.1 % for k = 3 and 6.3 % for k = 4.
