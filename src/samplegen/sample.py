"""In-memory sample with the fields of docs/definitions/sample.md (section 1)."""

from dataclasses import dataclass, field

import numpy as np

# Where a sample comes from. Each source has its own folder: samples/<source>/
SYNTHETIC = "synthetic"  # our shape generator
REFERENCE = "reference"  # hand-made examples (stored with the synthetic samples)
FLOORSET = "floorset"  # converted from the FloorSet-Prime dataset


@dataclass(eq=False)
class Sample:
    """One module inside its window. ``A is None`` means every cell weighs 1."""

    name: str
    source: str
    shape: str
    level: str
    n_rows: int
    n_cols: int
    weight_mode: str
    seed: int | None
    k_zero: int
    M: np.ndarray
    A: np.ndarray | None = None
    meta: dict = field(default_factory=dict)  # source-specific details (e.g. original polygon)

    @property
    def weights(self) -> np.ndarray:
        """Weight of every cell (all 1 when ``A`` is None)."""
        return np.ones(self.M.shape) if self.A is None else self.A

    @property
    def module_weight(self):
        """Total weight of the 1s (denominator of the relative error)."""
        return _plain_number(self.weights[self.M].sum())

    @property
    def total_weight(self):
        """Total weight of the whole window."""
        return _plain_number(self.weights.sum())

    def to_dict(self) -> dict:
        """Fields in the order and with the names used in the JSON files."""
        return {
            "name": self.name,
            "source": self.source,
            "shape": self.shape,
            "level": self.level,
            "N": self.n_rows,
            "C": self.n_cols,
            "weight_mode": self.weight_mode,
            "seed": self.seed,
            "k_zero": self.k_zero,
            "meta": self.meta,
            "M": self.M.astype(int).tolist(),
            "A": None if self.A is None else self.A.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Sample":
        return cls(
            name=data["name"],
            source=data["source"],
            shape=data["shape"],
            level=data["level"],
            n_rows=data["N"],
            n_cols=data["C"],
            weight_mode=data["weight_mode"],
            seed=data["seed"],
            k_zero=data["k_zero"],
            M=np.array(data["M"], dtype=bool),
            A=None if data["A"] is None else np.array(data["A"], dtype=float),
            meta=data.get("meta", {}),
        )


def _plain_number(value):
    """Python int when the value is whole (cleaner JSON/CSV), float otherwise."""
    value = float(value)
    return int(value) if value.is_integer() else value
