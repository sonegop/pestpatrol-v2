"""Score the model the DigiAgriApp server runs today, the way the server runs it.

Reproduces `onnx_insect_prediction` from digiagriapp-server src/remotesensing/functions.py
(main branch, read 2026-12-14): letterbox to 1280 on a grey (128) canvas with INTER_CUBIC,
YOLOv8 raw output (1, 6, N), class = argmax, integer box truncation, then
cv2.dnn.NMSBoxes(boxes as [x1, y1, x2, y2], scores, conf, 0.9). NMSBoxes expects [x, y, w, h],
so `--nms fixed` converts the boxes first to separate the effect of that call.

AP uses conf 0.001 through the same pipeline; the operating point uses the server's conf 0.3.

  python scripts/eval_server_model.py --onnx scaphoideus_orientus_detection.onnx \
      --data <InsectDetection/data> --folds configs/folds.csv --nms as_is \
      --out outputs/export/server_model_holdout_as_is.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_onnx import accuracy, to_dets  # noqa: E402
from ppv2.predict import dets_to_json  # noqa: E402
from summarize import ground_truth  # noqa: E402

IMGSZ = 1280
SERVER_CONF = 0.3
SERVER_IOU = 0.9


def server_predict(session, rgb: np.ndarray, conf: float, nms: str) -> np.ndarray:
    """(n, 6) [x1, y1, x2, y2, score, cls] as the server computes them."""
    ih, iw = rgb.shape[:2]
    scale = min(IMGSZ / iw, IMGSZ / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    canvas = np.full((IMGSZ, IMGSZ, 3), 128, np.uint8)
    pad_w, pad_h = (IMGSZ - nw) // 2, (IMGSZ - nh) // 2
    canvas[pad_h:pad_h + nh, pad_w:pad_w + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
    blob = np.expand_dims(np.transpose(canvas / 255.0, (2, 0, 1)), 0).astype(np.float32)
    out = session.run(None, {session.get_inputs()[0].name: blob})[0][0]  # (6, N)
    scores = out[4:6].T
    cls = scores.argmax(1)
    score = scores.max(1)
    keep = score > conf
    xc, yc, w, h = out[0, keep], out[1, keep], out[2, keep], out[3, keep]
    r = [np.trunc(v) for v in (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)]  # int() in the server
    x1, x2 = (np.trunc((v - pad_w) / scale) for v in (r[0], r[2]))
    y1, y2 = (np.trunc((v - pad_h) / scale) for v in (r[1], r[3]))
    boxes = np.column_stack([x1, y1, x2, y2]).astype(int)
    s, c = score[keep], cls[keep]
    nms_boxes = boxes if nms == "as_is" else np.column_stack([x1, y1, x2 - x1, y2 - y1]).astype(int)
    idx = np.array(cv2.dnn.NMSBoxes(nms_boxes.tolist(), s.tolist(), conf, SERVER_IOU), dtype=int).reshape(-1)
    return np.column_stack([boxes[idx], s[idx], c[idx]]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--nms", choices=("as_is", "fixed"), default="as_is")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import onnxruntime as ort

    names = [r["image"] for r in csv.DictReader(open(args.folds)) if r["holdout"] == "test"]
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    preds = {}
    for n in names:
        p = args.data / "images" / n
        rgb = np.array(Image.open(p).convert("RGB"))  # the server reads uploads with PIL
        preds[n] = to_dets(server_predict(sess, rgb, 0.001, args.nms))
    gts = {k: v for k, v in ground_truth(args.data).items() if k in preds}
    thr = {0: SERVER_CONF, 1: SERVER_CONF}
    report = dict(onnx=str(args.onnx), nms=args.nms, images=len(preds), accuracy=accuracy(gts, preds, thr))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    args.out.with_suffix(".predictions.json").write_text(json.dumps(dets_to_json(preds)))
    a = report["accuracy"]
    print(args.nms, {k: round(a[k], 3) for k in ("mAP50", "mAP50_95", "ST_F1", "OI_F1", "ST_count_MAE",
                                                  "OI_count_MAE", "ST_FP_per_empty_image", "OI_FP_per_empty_image")})


if __name__ == "__main__":
    main()
