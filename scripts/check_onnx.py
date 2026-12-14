"""Check an exported ONNX model + torch-free tiled inference against the PyTorch path.

Runs `pestpatrol_tiled.predict_tiled` (onnxruntime, CPU by default = the DigiAgriApp server
runtime), with the tile spec and per-class thresholds stored in the model's metadata, on a split's images and compares with PyTorch `predict_sliced` predictions, either a
saved predictions.json (--reference) or computed here from the .pt (--pt):
  - accuracy on the ground truth for both (mAP50, mAP50-95, F1 / count error at the thresholds);
  - agreement: per-image counts at the thresholds, and reference boxes (conf >= 0.25) matched by
    an ONNX box of the same class with IoU >= 0.9;
  - seconds per image.

  python scripts/check_onnx.py --onnx D.onnx --data <InsectDetection/data> --folds configs/folds.csv \
      --split holdout --reference outputs/runs/D_26s_tile3072/holdout/predictions.json \
      --out outputs/export/check_holdout.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppv2.dataset import CLASSES  # noqa: E402
from ppv2.metrics import Det, ap_per_class, iou_matrix, map_summary  # noqa: E402
from ppv2.predict import dets_from_json, dets_to_json  # noqa: E402
from pestpatrol_tiled import model_info, predict_tiled  # noqa: E402
from summarize import ground_truth, op_block  # noqa: E402

AGREE_CONF = 0.25
AGREE_IOU = 0.9


def split_images(folds: Path, split: str) -> list[str]:
    rows = list(csv.DictReader(open(folds)))
    if split == "all":
        return [r["image"] for r in rows]
    if split == "holdout":
        return [r["image"] for r in rows if r["holdout"] == "test"]
    raise ValueError(f"--split must be holdout or all, got '{split}'")


def to_dets(rows: np.ndarray) -> list[Det]:
    return [Det(int(r[5]), float(r[4]), (float(r[0]), float(r[1]), float(r[2]), float(r[3]))) for r in rows]


def accuracy(gts, preds, thr) -> dict:
    return {**map_summary(ap_per_class(gts, preds, list(CLASSES)), CLASSES), **op_block(gts, preds, thr)}


def agreement(ref: dict[str, list[Det]], new: dict[str, list[Det]], thr: dict[int, float]) -> dict:
    same_counts, max_dcount, matched, total, dconf = 0, 0, 0, 0, []
    for name, r in ref.items():
        n = new[name]
        dc = max(abs(sum(d.cls == c and d.conf >= t for d in r) - sum(d.cls == c and d.conf >= t for d in n))
                 for c, t in thr.items())
        same_counts += dc == 0
        max_dcount = max(max_dcount, dc)
        for c in CLASSES:
            rb = [d for d in r if d.cls == c and d.conf >= AGREE_CONF]
            nb = [d for d in n if d.cls == c]
            total += len(rb)
            if not rb or not nb:
                continue
            iou = iou_matrix(np.array([d.box for d in rb]), np.array([d.box for d in nb]))
            best = iou.argmax(1)
            ok = iou[np.arange(len(rb)), best] >= AGREE_IOU
            matched += int(ok.sum())
            dconf += [abs(rb[i].conf - nb[best[i]].conf) for i in np.flatnonzero(ok)]
    return dict(images=len(ref), images_same_counts=same_counts, max_abs_count_diff=max_dcount,
                ref_boxes=total, ref_boxes_matched=matched,
                median_abs_conf_diff=float(np.median(dconf)) if dconf else float("nan"),
                p99_abs_conf_diff=float(np.percentile(dconf, 99)) if dconf else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ref_src = ap.add_mutually_exclusive_group(required=True)
    ref_src.add_argument("--reference", type=Path, help="PyTorch predictions.json for these images")
    ref_src.add_argument("--pt", type=Path, help="compute the PyTorch reference from these weights")
    ap.add_argument("--providers", default="CPUExecutionProvider")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import onnxruntime as ort

    names = split_images(args.folds, args.split)
    paths = [args.data / "images" / n for n in names]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")

    sess = ort.InferenceSession(str(args.onnx), providers=args.providers.split(","))
    info = model_info(sess)
    if info.names != CLASSES:
        raise ValueError(f"model classes {info.names} != training classes {CLASSES}")
    spec, thr = info.spec, info.thresholds
    new, secs = {}, []
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise FileNotFoundError(p)
        t0 = time.perf_counter()
        new[p.name] = to_dets(predict_tiled(sess, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), spec))
        secs.append(time.perf_counter() - t0)

    if args.reference:
        ref = dets_from_json(json.loads(args.reference.read_text()))
    else:
        from ultralytics import YOLO

        from ppv2.predict import predict_sliced
        from ppv2.tiling import TileSpec
        ref = predict_sliced(YOLO(str(args.pt)), paths, TileSpec(**vars(spec)))
    if set(ref) != set(new):
        raise ValueError(f"reference covers {len(ref)} images, ONNX run {len(new)}: image sets differ")

    gts = {k: v for k, v in ground_truth(args.data).items() if k in new}
    report = dict(
        onnx=str(args.onnx), onnx_sha256=hashlib.sha256(args.onnx.read_bytes()).hexdigest(), split=args.split, thresholds=thr, tile_spec=vars(spec), providers=sess.get_providers(),
        seconds_per_image=dict(median=float(np.median(secs)), p90=float(np.percentile(secs, 90)),
                               max=float(np.max(secs))),
        cpu=platform.processor() or platform.machine(), ort=ort.__version__,
        accuracy=dict(pytorch=accuracy(gts, ref, thr), onnx=accuracy(gts, new, thr)),
        agreement=agreement(ref, new, thr),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    args.out.with_suffix(".predictions.json").write_text(json.dumps(dets_to_json(new)))
    print(json.dumps({k: report[k] for k in ("seconds_per_image", "agreement")}, indent=1))
    for k in ("mAP50", "mAP50_95", "ST_F1", "OI_F1", "ST_count_MAE", "OI_count_MAE"):
        print(f"{k:14} pytorch {report['accuracy']['pytorch'][k]:.4f}  onnx {report['accuracy']['onnx'][k]:.4f}")


if __name__ == "__main__":
    main()
