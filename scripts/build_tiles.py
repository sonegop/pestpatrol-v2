"""Cut every dataset image into tiles (one pool shared by all folds; folds select by source image).

  python scripts/build_tiles.py --data <dir with images/ labels/> --out <pool>/tiles_<tag>
Writes images/<stem>__x<x0>_y<y0>.jpg, labels/<same>.txt (YOLO), index.csv, plus one whole-image
view per image (<stem>__global.jpg, long side = tile) for insects too large for the tile overlap.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.dataset import read_items  # noqa: E402
from ppv2.tiling import TileSpec, clip_box, global_view_min_side, scale_factor, windows  # noqa: E402

MIN_VISIBLE = 0.5


def tile_labels(item, w: int, h: int, s: float, win) -> list[str]:
    lines = []
    tw, th = win.x1 - win.x0, win.y1 - win.y0
    for l in item.labels:
        box = ((l.xc - l.w / 2) * w * s, (l.yc - l.h / 2) * h * s, (l.xc + l.w / 2) * w * s, (l.yc + l.h / 2) * h * s)
        c = clip_box(box, win, MIN_VISIBLE)
        if c is not None:
            x1, y1, x2, y2 = c
            lines.append(f"{l.cls} {(x1 + x2) / 2 / tw:.6f} {(y1 + y2) / 2 / th:.6f} {(x2 - x1) / tw:.6f} {(y2 - y1) / th:.6f}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--long-side", type=int, default=3072)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=320)
    args = ap.parse_args()
    spec = TileSpec(args.long_side, args.tile, args.overlap)

    items = read_items(args.data / "images", args.data / "labels")
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    rows, n_lab_in, n_lab_out = [], 0, 0
    for it in items:
        img = cv2.imread(str(args.data / "images" / it.name))
        h, w = img.shape[:2]
        s = scale_factor(w, h, spec.long_side)
        im = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        H, W = im.shape[:2]
        covered = set()
        for v in windows(W, H, spec.tile, spec.overlap):
            stem = f"{Path(it.name).stem}__x{v.x0}_y{v.y0}"
            cv2.imwrite(str(args.out / "images" / f"{stem}.jpg"), im[v.y0:v.y1, v.x0:v.x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = tile_labels(it, w, h, s, v)
            (args.out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            # which original boxes are fully inside this tile
            for k, l in enumerate(it.labels):
                b = ((l.xc - l.w / 2) * W, (l.yc - l.h / 2) * H, (l.xc + l.w / 2) * W, (l.yc + l.h / 2) * H)
                if clip_box(b, v, 0.999) is not None:
                    covered.add(k)
            rows.append([stem, it.name, it.source, v.x0, v.y0, v.x1, v.y1, f"{s:.6f}", len(lines)])
        # whole-image view: every label, image scaled to long side = tile
        g = spec.tile / max(w, h)
        stem = f"{Path(it.name).stem}__global"
        cv2.imwrite(str(args.out / "images" / f"{stem}.jpg"),
                    cv2.resize(img, (round(w * g), round(h * g)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = [f"{l.cls} {l.xc:.6f} {l.yc:.6f} {l.w:.6f} {l.h:.6f}" for l in it.labels]
        (args.out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append([stem, it.name, it.source, 0, 0, round(w * g), round(h * g), f"{g:.6f}", len(lines)])
        for k, l in enumerate(it.labels):  # large insects are covered by the whole-image view
            if max(l.w * W, l.h * H) > global_view_min_side(spec):
                covered.add(k)
        n_lab_in += len(it.labels)
        n_lab_out += len(covered)
    if n_lab_out != n_lab_in:
        raise RuntimeError(f"{n_lab_in - n_lab_out} small insects are not fully inside any tile: increase overlap")
    with open(args.out / "index.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["tile", "image", "source", "x0", "y0", "x1", "y1", "scale", "n_labels"])
        wr.writerows(rows)
    print(f"{spec.tag}: {len(items)} images -> {len(rows)} tiles (incl. {len(items)} whole-image views); "
          f"all {n_lab_in} labels covered (fully inside a tile, or large enough for the whole-image view)")


if __name__ == "__main__":
    main()
