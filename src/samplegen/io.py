"""Sample files: ``json/{name}.json`` (source of truth) and ``index.csv`` (derived).

See docs/definitions/sample.md, section 7.
"""

import csv
import json
from pathlib import Path

from samplegen.sample import Sample

JSON_DIR = "json"
INDEX_FILE = "index.csv"
INDEX_COLUMNS = [
    "name", "source", "shape", "level", "N", "C", "weight_mode", "seed",
    "k_zero", "module_weight", "total_weight", "file",
]


def to_json_text(sample: Sample) -> str:
    """JSON text with one matrix row per line (easy to read)."""
    lines = []
    for key, value in sample.to_dict().items():
        if key in ("M", "A") and value is not None:
            rows = ",\n".join(f"    {json.dumps(row)}" for row in value)
            lines.append(f'  "{key}": [\n{rows}\n  ]')
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


def write_sample(sample: Sample, root: Path) -> Path:
    """Write ``root/json/{name}.json`` and return its path."""
    path = Path(root) / JSON_DIR / f"{sample.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json_text(sample), encoding="utf-8")
    return path


def read_sample(path: Path) -> Sample:
    return Sample.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def write_index(root: Path) -> Path:
    """Rebuild ``root/index.csv`` from every JSON file in ``root/json``."""
    root = Path(root)
    rows = []
    for path in sorted((root / JSON_DIR).glob("*.json")):
        s = read_sample(path)
        rows.append({
            "name": s.name,
            "source": s.source,
            "shape": s.shape,
            "level": s.level,
            "N": s.n_rows,
            "C": s.n_cols,
            "weight_mode": s.weight_mode,
            "seed": "" if s.seed is None else s.seed,
            "k_zero": s.k_zero,
            "module_weight": s.module_weight,
            "total_weight": s.total_weight,
            "file": path.relative_to(root).as_posix(),
        })
    index = root / INDEX_FILE
    with index.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return index


def read_index(root: Path) -> list[dict]:
    """Rows of ``root/index.csv`` as dictionaries (values are strings)."""
    with (Path(root) / INDEX_FILE).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_samples(root: Path, **filters) -> list[Sample]:
    """Load the samples whose index row matches every filter, e.g. ``shape="L", level="small"``."""
    root = Path(root)
    selected = [
        row for row in read_index(root)
        if all(row[key] == str(value) for key, value in filters.items())
    ]
    return [read_sample(root / row["file"]) for row in selected]
