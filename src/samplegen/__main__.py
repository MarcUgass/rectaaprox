"""Command line, one sub-command per data source.

    python -m samplegen synthetic [--out samples/synthetic] [--copies 3] [--levels ...] [--clean]
    python -m samplegen floorset  [--raw data/raw/floorset/PrimeTensorDataTest]
                                  [--out samples/floorset] [--pixel 1] [--clean]
"""

import argparse
import time
from collections import Counter
from pathlib import Path

from samplegen import config


def _report(samples, out: Path, start: float) -> None:
    print(f"{len(samples)} samples written to {out} in {time.perf_counter() - start:.1f} s")
    for level, n in Counter(s.level for s in samples).items():
        print(f"  {level}: {n}")


def run_synthetic(args) -> None:
    from samplegen.generate import generate_all

    start = time.perf_counter()
    samples = generate_all(args.out, copies=args.copies, levels=args.levels, clean=args.clean)
    _report(samples, args.out, start)


def run_floorset(args) -> None:
    from samplegen.sources.floorset import convert

    start = time.perf_counter()
    samples, skipped = convert(args.raw, args.out, pixel=args.pixel, clean=args.clean)
    _report(samples, args.out, start)
    for reason, n in skipped.items():
        print(f"  skipped ({reason}): {n}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m samplegen",
                                     description="Build samples from each data source.")
    sources = parser.add_subparsers(dest="source", required=True)

    syn = sources.add_parser("synthetic", help="generate synthetic samples")
    syn.add_argument("--out", type=Path, default=Path("samples/synthetic"))
    syn.add_argument("--copies", type=int, default=config.DEFAULT_COPIES,
                     help=f"samples per combination (default: {config.DEFAULT_COPIES})")
    syn.add_argument("--levels", nargs="+", choices=list(config.LEVELS),
                     help="only these levels (default: all)")
    syn.add_argument("--clean", action="store_true", help="delete OUT/json/*.json first")
    syn.set_defaults(run=run_synthetic)

    fs = sources.add_parser("floorset", help="convert FloorSet-Prime floorplans (needs torch)")
    fs.add_argument("--raw", type=Path, default=Path("data/raw/floorset/PrimeTensorDataTest"),
                    help="folder with config_*/primelabel_*.pth")
    fs.add_argument("--out", type=Path, default=Path("samples/floorset"))
    fs.add_argument("--pixel", type=int, default=1,
                    help="pixel size in FloorSet units (1 = exact, default)")
    fs.add_argument("--clean", action="store_true", help="delete OUT/json/*.json first")
    fs.set_defaults(run=run_floorset)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
