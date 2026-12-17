"""One-time external test of frozen v2 on the Turin sticky-trap images (Zenodo 20553173, grouped_split_subset, CC BY 4.0).

Protocol: committed before any image was scored (analysis record, see results/followup/README.md).
Run from the repository root (--turin: the extracted subset, see results/followup/README.md):
  uv run --extra analysis python scripts/followup/turin_test.py predict --scale shipped --turin <grouped_plit_subset>
  uv run --extra analysis python scripts/followup/turin_test.py predict --scale native --turin <grouped_plit_subset>
  uv run --extra analysis python scripts/followup/turin_test.py score --turin <grouped_plit_subset>
shipped = v2 as released (long side enlarged to 3072 px). native = same weights, thresholds and tiles, image not resized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FOLLOWUP = REPO / "results/followup"
OUT = REPO / "results/summary/followup"
sys.path[:0] = [str(REPO / "src")]
import pestpatrol_tiled as pp  # noqa: E402
from ppv2.metrics import Det, ap_per_class, map_summary, operating_point  # noqa: E402

TURIN = FOLLOWUP / "turin"  # predictions of frozen v2; the images are passed with --turin (folder grouped_plit_subset, spelled like this in the archive)
MODEL = REPO / "weights/pestpatrol_v2_yolo26s_tiles.onnx"
CLASSES = {0: "ST", 1: "OI"}
SETS = {"open (train + validation)": ("train", "validation"), "reserved (test)": ("test",), "all": ("train", "validation", "test")}
N_IMAGES, N_BOOT = {"train": 739, "validation": 128, "test": 185}, 10_000


def images(data: Path, split: str) -> list[Path]:
    out = sorted(p for p in (data / "images" / split).iterdir() if p.suffix.lower() in {".png", ".jpg"})
    if len(out) != N_IMAGES[split]:
        raise ValueError(f"{split}: {len(out)} images, expected {N_IMAGES[split]}")
    return out


def capture_day(name: str) -> str:
    """Last YYMMDD of 2025 or 2026 in the file name (some names also carry the trap date); else the file is its own day."""
    days = re.findall(r"(?<!\d)(2[56](?:0[1-9]|1[0-2])\d{2})(?!\d)", name)
    return days[-1] if days else name


def truth(path: Path, split: str) -> list[Det]:
    """Labels of an image at <subset>/images/<split>/<name>, read from <subset>/labels/<split>/."""
    with Image.open(path) as im:
        w, h = im.size
    out = []
    for ln in (path.parents[2] / "labels" / split / f"{path.stem}.txt").read_text().splitlines():
        if ln.strip():
            c, x, y, bw, bh = ln.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            out.append(Det(int(c), 1.0, (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
    return out


def predict_one(session, info, rgb: np.ndarray, scale: str) -> list[Det]:
    spec = info.spec if scale == "shipped" else pp.TileSpec(max(rgb.shape[:2]), info.spec.tile, info.spec.overlap)
    return [Det(int(c), float(s), (float(x1), float(y1), float(x2), float(y2))) for x1, y1, x2, y2, s, c in pp.predict_tiled(session, rgb, spec)]


def per_image(gt: Mapping[str, Sequence[Det]], pred: Mapping[str, Sequence[Det]], thr: Mapping[int, float]) -> np.ndarray:
    """(image, class, [true, counted, TP, FP, FN])"""
    rows = []
    for n, g in gt.items():
        o = [operating_point({n: g}, {n: pred.get(n, ())}, c, thr[c]) for c in CLASSES]
        rows.append([[x["TP"] + x["FN"], x["TP"] + x["FP"], x["TP"], x["FP"], x["FN"]] for x in o])
    return np.array(rows, dtype=float)


def measures(a: np.ndarray) -> dict[str, float]:
    err, t, empty = np.abs(a[:, :, 1] - a[:, :, 0]), a.sum(0), a[:, :, 0].sum(1) == 0
    f1 = 2 * t[:, 2] / np.maximum(2 * t[:, 2] + t[:, 3] + t[:, 4], 1)
    out = {"MAE macro": err.mean(), "zero-count MAE macro": a[:, :, 0].mean()}
    for c, n in CLASSES.items():
        out |= {f"MAE {n}": err[:, c].mean(), f"bias {n}": (a[:, c, 1] - a[:, c, 0]).mean(), f"F1 {n}": f1[c], f"precision {n}": t[c, 2] / max(t[c, 1], 1),
                f"recall {n}": t[c, 2] / max(t[c, 0], 1), f"false {n} per empty image": a[empty, c, 1].mean() if empty.any() else float("nan")}
    return {k: float(v) for k, v in out.items()}


def day_bootstrap(stat, days: Sequence[str], seed: int = 42) -> dict[str, list[float]]:
    """95% percentile intervals of stat(row indices), resampling whole capture days."""
    groups = [np.flatnonzero(np.array(days) == d) for d in sorted(set(days))]
    rng = np.random.default_rng(seed)
    draws = [stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(N_BOOT)]
    return {k: [round(float(q), 3) for q in np.nanpercentile([d[k] for d in draws], [2.5, 97.5])] for k in draws[0]}


def cmd_predict(scale: str, data: Path) -> None:
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if sha not in (REPO / "weights/SHA256SUMS").read_text():
        raise ValueError("the model is not the released v2")
    session, t0 = pp.load_session(str(MODEL)), time.time()
    info, out = pp.model_info(session), {}
    for split in N_IMAGES:
        for p in images(data, split):
            rgb = np.array(Image.open(p).convert("RGB"))
            out[f"{split}/{p.name}"] = [[d.cls, round(d.conf, 5), *(round(v, 2) for v in d.box)] for d in predict_one(session, info, rgb, scale)]
            if len(out) % 100 == 0:
                print(len(out), round(time.time() - t0), "s", flush=True)
    (TURIN / f"predictions_{scale}.json").write_text(json.dumps({"model_sha256": sha, "scale": scale, "seconds": time.time() - t0, "thresholds": info.thresholds, "predictions": out}))
    print("done", scale, len(out))


def cmd_score(data: Path) -> None:
    gt = {f"{s}/{p.name}": truth(p, s) for s in N_IMAGES for p in images(data, s)}
    runs = {s: json.loads((TURIN / f"predictions_{s}.json").read_text()) for s in ("shipped", "native")}
    out: dict = {"model_sha256": runs["shipped"]["model_sha256"], "seconds": {s: round(r["seconds"]) for s, r in runs.items()}}
    for name, splits in SETS.items():
        sub = {k: v for k, v in gt.items() if k.split("/")[0] in splits}
        days, table = [capture_day(k.split("/")[1]) for k in sub], {}
        block = out[name] = {"images": len(sub), "capture days": len(set(days)), "empty images": sum(not v for v in sub.values()),
                             **{n: sum(d.cls == c for v in sub.values() for d in v) for c, n in CLASSES.items()}}
        for scale, r in runs.items():
            pred = {k: [Det(int(c), s, tuple(b)) for c, s, *b in r["predictions"][k]] for k in sub}
            a = table[scale] = per_image(sub, pred, {int(c): t for c, t in r["thresholds"].items()})
            ci, ap = day_bootstrap(lambda i, a=a: measures(a[i]), days), map_summary(ap_per_class(sub, pred, list(CLASSES)), CLASSES)
            block[scale] = {**{k: [round(v, 3), *ci[k]] for k, v in measures(a).items()}, "mAP50": round(ap["mAP50"], 3), "mAP50_95": round(ap["mAP50_95"], 3)}

        def change(i, t=table):
            s, n = measures(t["shipped"][i]), measures(t["native"][i])
            return {k: n[k] - s[k] for k in ("MAE macro", "F1 ST", "F1 OI")}

        ci = day_bootstrap(change, days)
        block["native minus shipped"] = {k: [round(v, 3), *ci[k]] for k, v in change(np.arange(len(sub))).items()}
    (OUT / "turin_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    pr, sc = sp.add_parser("predict"), sp.add_parser("score")
    pr.add_argument("--scale", choices=("shipped", "native"), required=True)
    for p in (pr, sc):
        p.add_argument("--turin", type=Path, required=True)
    args = ap.parse_args()
    cmd_predict(args.scale, args.turin) if args.cmd == "predict" else cmd_score(args.turin)


if __name__ == "__main__":
    main()
