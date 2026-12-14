"""Predict a split's test images with an existing checkpoint (e.g. the deployed PEST PATROL model),
writing predictions.json + manifest.json in the same layout as train_run.py.

  python scripts/predict_existing.py --weights <best.pt> --name Z_deployed_v8m640 --imgsz 640 \
      --split holdout --folds configs/folds.csv --data <dir> --out outputs/runs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppv2.predict import dets_to_json, predict_full  # noqa: E402
from train_run import sha256, split_names  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from ultralytics import YOLO

    _, test = split_names(args.folds, args.split)
    run = args.out / args.name / args.split
    run.mkdir(parents=True, exist_ok=True)
    preds = predict_full(YOLO(str(args.weights)), [args.data / "images" / n for n in test], args.imgsz)
    (run / "predictions.json").write_text(json.dumps(dets_to_json(preds)))
    (run / "manifest.json").write_text(json.dumps(dict(
        candidate=args.name, split=args.split, weights=str(args.weights), weights_sha256=sha256(args.weights),
        imgsz=args.imgsz, n_test_images=len(preds), note="existing checkpoint, not retrained"), indent=1))
    print(f"{len(preds)} images -> {run}")


if __name__ == "__main__":
    main()
