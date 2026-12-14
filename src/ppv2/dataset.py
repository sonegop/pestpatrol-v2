"""Dataset index for the ST/OI sticky-trap dataset (Checola et al. 2024).

Pure functions over file names and YOLO label text; I/O only in `read_*`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CLASSES: dict[int, str] = {0: "ST", 1: "OI"}

# Image source, from file-name patterns; checked against Table 1 of the paper
# (scanned 390, laboratory 157 = IMG + PXL, field 18, smart trap 50).
_SOURCE_RULES: tuple[tuple[str, str], ...] = (
    (r"^2024\d{4}_\d{6}_\d{4}\.jpg$", "scan_2024"),
    (r"^2023\d{4}_\d{6}_\d{4}\.jpg$", "scan_2023"),
    (r"^\d{8}_\d{2}\.jpg$", "smarttrap"),
    (r"^IMG_\d+\.jpg$", "lab_IMG"),
    (r"^PXL_\d+_\d+\.jpg$", "lab_PXL"),
)
FIELD_PREFIXES: tuple[str, ...] = ("Copia di ChisteAlessio", "Piovi", "Vervo", "Zanzo", "trappole")


@dataclass(frozen=True)
class Label:
    cls: int
    xc: float
    yc: float
    w: float
    h: float


@dataclass(frozen=True)
class Item:
    name: str            # image file name
    source: str
    labels: tuple[Label, ...]


def source_of(name: str) -> str:
    for pattern, source in _SOURCE_RULES:
        if re.match(pattern, name):
            return source
    if name.startswith(FIELD_PREFIXES):
        return "field"
    raise ValueError(f"cannot assign a source to image '{name}'")


def parse_labels(text: str, origin: str) -> tuple[Label, ...]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{origin}:{i}: expected 5 fields, got {len(parts)}")
        c, *vals = parts
        if int(c) not in CLASSES:
            raise ValueError(f"{origin}:{i}: unknown class id {c}")
        xc, yc, w, h = map(float, vals)
        if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)):
            raise ValueError(f"{origin}:{i}: coordinates outside [0, 1]")
        out.append(Label(int(c), xc, yc, w, h))
    return tuple(out)


def read_items(images_dir: Path, labels_dir: Path) -> tuple[Item, ...]:
    """Read the dataset index; fail fast on unpaired images/labels."""
    imgs = sorted(p.name for p in images_dir.glob("*.jpg"))
    lbls = sorted(p.stem for p in labels_dir.glob("*.txt"))
    missing = sorted(set(Path(n).stem for n in imgs) ^ set(lbls))
    if missing:
        raise ValueError(f"images without labels or labels without images: {missing[:10]}")
    return tuple(
        Item(n, source_of(n), parse_labels((labels_dir / f"{Path(n).stem}.txt").read_text(), n))
        for n in imgs
    )
