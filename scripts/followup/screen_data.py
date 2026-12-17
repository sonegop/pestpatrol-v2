"""Cut the open Turin images (train + validation) into a tile pool at native size. The reserved test part is never written to the pool.

  python screen_data.py --turin <dir with images/ labels/> --out <pool>/turin_open_native
Same tiles as v2 (1024 px, overlap 320, plus one whole-image view per image, MIN_VISIBLE 0.5), but the image is not resized first.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_tiles import MIN_VISIBLE, tile_labels  # noqa: E402
from ppv2.dataset import Item, parse_labels  # noqa: E402
from ppv2.tiling import TileSpec, Window, clip_box, windows  # noqa: E402

TILE, OVERLAP = 1024, 320
OPEN = {"train": 739, "validation": 128}
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 95]


def native_spec(w: int, h: int) -> TileSpec:
    return TileSpec(max(w, h), TILE, OVERLAP)


def uncovered(item: Item, w: int, h: int, wins: tuple[Window, ...]) -> int:
    """Labels that are neither fully inside a tile nor long enough for the whole-image view."""
    boxes = [((b.xc - b.w / 2) * w, (b.yc - b.h / 2) * h, (b.xc + b.w / 2) * w, (b.yc + b.h / 2) * h) for b in item.labels]
    return sum(max(b[2] - b[0], b[3] - b[1]) <= OVERLAP / 2 and not any(clip_box(b, v, 0.999) for v in wins) for b in boxes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for d in ("images", "labels"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    rows, n_boxes = [], 0
    for split, expected in OPEN.items():
        paths = sorted(p for p in (args.turin / "images" / split).iterdir() if p.suffix.lower() in {".png", ".jpg"})
        if len(paths) != expected:
            raise ValueError(f"{split}: {len(paths)} images, expected {expected}")
        for p in paths:
            item = Item(p.name, "turin", parse_labels((args.turin / "labels" / split / f"{p.stem}.txt").read_text(), p.name))
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            wins = windows(w, h, TILE, OVERLAP)
            if uncovered(item, w, h, wins):
                raise RuntimeError(f"{p.name}: insects not fully inside any tile")
            g = TILE / max(w, h)
            whole = cv2.resize(img, (round(w * g), round(h * g)), interpolation=cv2.INTER_AREA if g < 1 else cv2.INTER_LINEAR)
            views = [(f"x{v.x0}_y{v.y0}", img[v.y0:v.y1, v.x0:v.x1], tile_labels(item, w, h, 1.0, v)) for v in wins]
            if len(wins) > 1:  # a single window already is the whole image
                views.append(("global", whole, tile_labels(item, w, h, 1.0, Window(0, 0, w, h))))
            for tag, im, lines in views:
                stem = f"turin__{split}__{p.stem}__{tag}"
                cv2.imwrite(str(args.out / "images" / f"{stem}.jpg"), im, JPEG)
                (args.out / "labels" / f"{stem}.txt").write_text("".join(f"{ln}\n" for ln in lines))
                rows.append([stem, f"{split}/{p.name}", len(lines)])
            n_boxes += len(item.labels)
    with open(args.out / "index.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["tile", "image", "n_labels"], *rows])
    print(f"{sum(OPEN.values())} open Turin images, {n_boxes} insects -> {len(rows)} tiles (MIN_VISIBLE {MIN_VISIBLE})")


if __name__ == "__main__":
    main()
