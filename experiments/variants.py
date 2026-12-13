"""Named variants of the solvers, used by the benchmark and the notebooks.

A variant is a short name for a method plus ALL its options written out, so that its
meaning never changes even if the library defaults change later. To try a modification:

1. add it to the solver as a new value of an option (the old values stay in the code);
2. add a line here with a descriptive name;
3. compare: ``benchmark.py run --k 2 3 --method beam beam-plain <new-variant>``.

New variants go at the END of ``VARIANTS``: the charts give colours in this order, so the
existing variants keep their colour. If a method gains an option, or an option starts to matter for more values of k, update
``OPTIONS_USED`` below (the benchmark uses it to avoid running the same thing twice; a
test checks it). When a variant is no longer interesting, delete its line (and the option value in the
solver if nothing else uses it). Its results stay in its ``results/`` folder.

On the command line a variant can still get one-off options after a colon:
``beam:beam_width=20`` = the ``beam`` variant with a wider beam. A name that is not here
is taken as a method of ``solve`` (``auto``, ``exact``...) with only the options given.
"""

import inspect

from rectapprox.solve import METHODS, default_method

# name: (method of solve, options). Every option is written, so that a change of a
# default in the library never changes what a name means (a test checks it).
VARIANTS = {
    # exact solvers (method "exact" = "guillotine" limited to k <= 3, where it is optimal):
    # k = 1 with Kadane's method and the matrix compressed first. ("exact" meant the brute force for k = 1 before 2026-11-27
    # and no compression before 2026-11-30: see the run.json of older runs.)
    "exact": ("exact", {"k1_algorithm": "kadane", "compress": True}),
    # All the variants run on the compressed matrix (identical consecutive rows and columns
    # merged), as solve does by default since 2026-11-30 (before: see the run.json of
    # older runs). compress=False is still available as a one-off option.
    # beam: best rectangle of every band + optimistic score (exact for k = 2)
    "beam": ("beam", {"score": "optimistic", "beam_width": 10, "compress": True}),
    # beam that only ranks partial solutions by their current gain (no lookahead)
    "beam-plain": ("beam", {"score": "gain", "beam_width": 10, "compress": True}),
    # exact, with k = 1 solved by brute force (the reference, ~200x slower than Kadane)
    "exact-brute": ("exact", {"k1_algorithm": "brute", "compress": True}),
    # MILP (exact for any k if it finishes within time_limit seconds), one per backend.
    # max_variables=50000: larger models are not even built ("too large" in the results);
    # run without the limit with a one-off option: milp-highs:max_variables=None
    # (called "milp" until 2026-12-09: runs made before use that name for this variant)
    "milp-highs": ("milp", {"backend": "highs", "time_limit": 60.0, "threads": None, "compress": True,
                            "reduce": False, "max_variables": 50000}),
    "milp-cpsat": ("milp", {"backend": "cpsat", "time_limit": 60.0, "threads": None, "compress": True,
                            "reduce": False, "max_variables": 50000}),
    "milp-scip": ("milp", {"backend": "scip", "time_limit": 60.0, "threads": None, "compress": True,
                           "reduce": False, "max_variables": 50000}),
    # MILP without the rectangles that have a border not adding gain (same optimum, fewer variables)
    "milp-reduce": ("milp", {"backend": "highs", "time_limit": 60.0, "threads": None, "compress": True,
                             "reduce": True, "max_variables": 50000}),
    # straight cuts for any k: the exact solvers for k <= 3, then the table over every region
    # (best solution that straight cuts can separate; it can miss "pinwheels")
    "guillotine": ("guillotine", {"k1_algorithm": "kadane", "compress": True}),
    # cut the shape along chords into its k_zero rectangles (error 0 if k >= k_zero), then
    # drop / merge pieces step by step down to k. (The other option, "chords-keep" = keep the
    # k pieces with the most gain as they are, lost by far and was deleted on 2026-12-11; its
    # rows stay in results/.)
    "chords-merge": ("chords", {"merge": "greedy", "compress": True}),
    # the same partition, then the best of: groups of consecutive bands (horizontal, then
    # vertical; dynamic programme) and the greedy merge above
    "chords-chain": ("chords", {"merge": "chain", "compress": True}),
    # best strip of every row (or column), then drop / join neighbours down to k
    "strips": ("strips", {"compress": True}),
}


def _number(text: str):
    if text == "None":
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_spec(spec: str) -> tuple[str, dict]:
    """'beam:score=gain,beam_width=20' -> ('beam', {'score': 'gain', 'beam_width': 20})."""
    name, _, rest = spec.partition(":")
    options = {}
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition("=")
        options[key.strip()] = _number(value.strip())
    return name.strip(), options


def resolve(spec: str) -> tuple[str, dict]:
    """Method of ``solve`` and options for a command-line spec (variant or method)."""
    name, extra = parse_spec(spec)
    if name in VARIANTS:
        method, options = VARIANTS[name]
        return method, {**options, **extra}
    if name in METHODS or name == "auto":
        return name, extra
    raise ValueError(f"unknown variant or method {name!r}; known variants: {', '.join(VARIANTS)}")


def full_options(method: str, options: dict, k: int | None = None) -> dict:
    """``options`` plus every default value of the solver, as it will really run.

    ``auto`` is replaced by the method it uses for ``k`` (if known).
    """
    if method == "auto":
        if k is None:
            return {"method": "auto", **options}
        try:
            method = default_method(k)
        except NotImplementedError:
            return {"method": "auto (not implemented for this k)", **options}
    defaults = {}
    for p in list(inspect.signature(METHODS[method]).parameters.values())[3:]:  # after matrix, k, weights
        if p.default is not inspect.Parameter.empty:
            defaults[p.name] = p.default
    return {"method": method, **defaults, **options}


# Options that change what each method computes, for a given k (and the other options).
# An option that is not listed is ignored by the method for that k, so two variants that
# only differ in it compute exactly the same thing and the benchmark runs only one of them.
# A method that is not here is assumed to use all its options (nothing is skipped).
OPTIONS_USED = {
    # k1_algorithm only chooses how k = 1 is solved; k = 2 has a single algorithm
    "exact": lambda k, options: (["k1_algorithm"] if k == 1 else []) + ["compress"],
    # with k = 1 the beam just takes the best candidate: no pruning (beam_width) and
    # nothing to look ahead to (score)
    # (compress counts for every k: on ties it may pick another rectangle)
    "beam": lambda k, options: (["beam_width", "score"] if k >= 2 else []) + ["compress"],
    "guillotine": lambda k, options: (["k1_algorithm"] if k == 1 else []) + ["compress"],
    # threads is only passed to cpsat
    "milp": lambda k, options: ["backend", "time_limit", "compress", "reduce", "max_variables"]
    + (["threads"] if options.get("backend") == "cpsat" else []),
}


def what_runs(spec: str, k: int) -> tuple:
    """What a variant really computes for this k: (method, options that matter).

    Two variants with the same value give exactly the same result for this k.
    """
    method, options = resolve(spec)
    full = full_options(method, options, k)
    method = full.pop("method")
    used = OPTIONS_USED.get(method)
    if used is not None:
        keep = used(k, full)
        full = {key: value for key, value in full.items() if key in keep}
    return method, tuple(sorted(full.items()))


def same_as(specs: list[str], ks: list[int]) -> dict:
    """{(spec, k): earlier spec computing the same thing}: the ones not worth running."""
    same = {}
    for k in ks:
        seen = {}
        for spec in specs:
            key = what_runs(spec, k)
            if key in seen:
                same[(spec, k)] = seen[key]
            else:
                seen[key] = spec
    return same
