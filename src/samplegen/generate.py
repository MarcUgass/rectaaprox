"""Build the whole set of samples (samples/synthetic/README.md, section 5)."""

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from samplegen import config
from samplegen.io import JSON_DIR, write_index, write_sample
from rectapprox.kzero import k_zero
from samplegen.reference import REFERENCE_SAMPLES
from samplegen.sample import SYNTHETIC, Sample
from samplegen.shapes import (
    FAMILIES, fits, make_cut, make_free, make_kzero, make_named, parse_shape,
)
from samplegen.validate import validate_sample

STAIRCASE_KINDS = ("cut", "cutnotch")  # realistic shapes: more copies of them


@dataclass(frozen=True)
class SampleSpec:
    """What to generate. Same spec -> exactly the same sample."""

    shape: str
    level: str
    weight_mode: str
    seed: int

    def rng(self) -> np.random.Generator:
        # The seed is combined with the rest of the spec, so that "L seed 1" and
        # "U seed 1" do not share their random numbers.
        key = f"{self.shape}|{self.level}|{self.weight_mode}"
        return np.random.default_rng([self.seed, zlib.crc32(key.encode())])


def shapes_for_level(level_name: str) -> list[str]:
    """Every shape generated in a level (bigger levels allow more and harder shapes)."""
    level = config.LEVELS[level_name]
    big = level.max_size
    names = [f for f in FAMILIES if fits(f, big, big)]
    names += [f"stairs{s}" for s in range(config.STAIRS_MIN, level.max_kzero + 1)
              if fits(f"stairs{s}", big, big)]
    names += [f"free{n}" for n in range(1, level.max_notches + 1)]
    names += [f"kzero{k}" for k in range(1, level.max_kzero + 1)]
    names += [f"cut{c}" for c in range(1, 5)]
    names += [f"cutnotch{c}" for c in range(1, 5)]
    return names


def copies_for(shape: str, copies: int) -> int:
    """Staircase shapes (cut, cutnotch) get STAIRCASE_COPIES_FACTOR times more copies."""
    kind, _ = parse_shape(shape)
    return copies * config.STAIRCASE_COPIES_FACTOR if kind in STAIRCASE_KINDS else copies


def all_specs(copies: int = config.DEFAULT_COPIES, levels=None) -> list[SampleSpec]:
    """One spec per level x shape x weight mode x seed."""
    return [
        SampleSpec(shape, level, weight_mode, seed)
        for level in (levels or config.LEVELS)
        for shape in shapes_for_level(level)
        for weight_mode in config.WEIGHT_MODES
        for seed in range(1, copies_for(shape, copies) + 1)
    ]


def _random_size(spec: SampleSpec, rng: np.random.Generator) -> tuple[int, int]:
    level = config.LEVELS[spec.level]
    for _ in range(1000):
        n_rows = int(rng.integers(level.min_size, level.max_size + 1))
        n_cols = int(rng.integers(level.min_size, level.max_size + 1))
        if fits(spec.shape, n_rows, n_cols):
            return n_rows, n_cols
    raise RuntimeError(f"{spec.shape} does not fit in level {spec.level}")


def build_sample(spec: SampleSpec) -> Sample:
    if spec.weight_mode != "uniform":
        raise NotImplementedError(f"Weight mode {spec.weight_mode!r} is not available yet")
    rng = spec.rng()
    level = config.LEVELS[spec.level]
    kind, param = parse_shape(spec.shape)

    if kind == "kzero":
        m = make_kzero(param, level.min_size, level.max_size, rng)
    else:
        for _ in range(20):  # some sizes are too small for a shape: draw another size
            n_rows, n_cols = _random_size(spec, rng)
            try:
                if kind == "free":
                    m = make_free(n_rows, n_cols, param, rng)
                elif kind in STAIRCASE_KINDS:
                    m = make_cut(n_rows, n_cols, param, rng, notch=kind == "cutnotch")
                else:
                    m = make_named(spec.shape, n_rows, n_cols, rng)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"Could not build {spec.shape} in level {spec.level}")

    sample = Sample(
        name=f"{spec.shape}_{m.shape[0]}x{m.shape[1]}_{spec.weight_mode}_s{spec.seed}",
        source=SYNTHETIC,
        shape=spec.shape,
        level=spec.level,
        n_rows=m.shape[0],
        n_cols=m.shape[1],
        weight_mode=spec.weight_mode,
        seed=spec.seed,
        k_zero=k_zero(m),
        M=m,
        A=None,
    )
    validate_sample(sample)
    return sample


def generate_all(root: Path, copies: int = config.DEFAULT_COPIES, levels=None,
                 clean: bool = False) -> list[Sample]:
    """Generate, validate and write every sample plus the reference ones; rebuild the index.

    With ``clean=True`` the existing ``root/json/*.json`` files are deleted first, so
    that the index only lists the samples of this run.
    """
    root = Path(root)
    json_dir = root / JSON_DIR
    if clean and json_dir.exists():
        for old in json_dir.glob("*.json"):
            old.unlink()
    samples = [build_sample(spec) for spec in all_specs(copies, levels)]
    samples += [make() for make in REFERENCE_SAMPLES]
    for s in samples:
        write_sample(s, root)
    write_index(root)
    return samples
