"""Full-image and sliced (tiled) inference returning Det lists in original-image pixels.

The detector is passed in (an Ultralytics YOLO object); image reading is the only I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .metrics import Det
from .tiling import TileSpec, global_view_min_side, scale_factor, touches_interior_border, windows

PRED_CONF = 0.001   # keep the full ranking for AP
MAX_DET = 1000      # lab traps can hold > 300 insects per tile


def _dets(result, scale: float = 1.0, offset: tuple[int, int] = (0, 0)) -> list[Det]:
    b = result.boxes
    xyxy = b.xyxy.cpu().numpy()
    xyxy = (xyxy + np.array([*offset, *offset])) / scale
    return [Det(int(c), float(s), tuple(float(v) for v in box))
            for c, s, box in zip(b.cls.tolist(), b.conf.tolist(), xyxy)]


def predict_full(model, paths: Sequence[Path], imgsz: int, batch: int = 8) -> dict[str, list[Det]]:
    out: dict[str, list[Det]] = {}
    for i in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[i:i + batch]]
        for p, r in zip(chunk, model.predict(chunk, imgsz=imgsz, conf=PRED_CONF, iou=0.7,
                                             max_det=MAX_DET, verbose=False)):
            out[Path(p).name] = _dets(r)
    return out


def merge_tiles(dets: list[Det], iou: float) -> list[Det]:
    """Class-wise NMS over detections pooled from overlapping tiles."""
    if not dets:
        return []
    import torch
    from torchvision.ops import batched_nms

    boxes = torch.tensor([d.box for d in dets], dtype=torch.float32)
    scores = torch.tensor([d.conf for d in dets])
    cls = torch.tensor([d.cls for d in dets])
    keep = batched_nms(boxes, scores, cls, iou).tolist()
    return [dets[k] for k in keep]


def predict_sliced(model, paths: Sequence[Path], spec: TileSpec, batch: int = 16,
                   margin: float = 4.0, nms_iou: float = 0.5) -> dict[str, list[Det]]:
    out: dict[str, list[Det]] = {}
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(p)
        h, w = img.shape[:2]
        s = scale_factor(w, h, spec.long_side)
        im = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        H, W = im.shape[:2]
        wins = windows(W, H, spec.tile, spec.overlap)
        dets: list[Det] = []
        for i in range(0, len(wins), batch):
            ws = wins[i:i + batch]
            crops = [im[v.y0:v.y1, v.x0:v.x1] for v in ws]
            for v, r in zip(ws, model.predict(crops, imgsz=spec.tile, conf=PRED_CONF, iou=0.7,
                                              max_det=MAX_DET, verbose=False)):
                local = _dets(r)  # tile coords
                dets += [Det(d.cls, d.conf, tuple(np.add(d.box, [v.x0, v.y0, v.x0, v.y0]) / s))
                         for d in local if not touches_interior_border(d.box, v, W, H, margin)]
        # whole-image view: only objects too large for the tile guarantee
        g = spec.tile / max(w, h)
        gim = cv2.resize(img, (round(w * g), round(h * g)), interpolation=cv2.INTER_AREA)
        big = global_view_min_side(spec) / s  # in original pixels
        dets += [d for d in _dets(model.predict([gim], imgsz=spec.tile, conf=PRED_CONF, iou=0.7,
                                                max_det=MAX_DET, verbose=False)[0], scale=g)
                 if max(d.box[2] - d.box[0], d.box[3] - d.box[1]) > big]
        out[p.name] = merge_tiles(dets, nms_iou)
    return out


def dets_to_json(preds: dict[str, list[Det]]) -> dict:
    return {n: [[d.cls, round(d.conf, 5), *[round(v, 2) for v in d.box]] for d in ds] for n, ds in preds.items()}


def dets_from_json(obj: dict) -> dict[str, list[Det]]:
    return {n: [Det(int(r[0]), float(r[1]), tuple(r[2:6])) for r in rows] for n, rows in obj.items()}
