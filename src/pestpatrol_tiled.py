"""PEST PATROL v2 detector: tiled inference with the exported YOLO26s ONNX model.

Standalone (numpy, OpenCV, onnxruntime; no torch, no Ultralytics) so the same file runs in the
DigiAgriApp server and in the local FEM tools. It mirrors the PyTorch path used for validation
(model_v2 `ppv2.predict.predict_sliced`): the image is rescaled to a long side of 3072 px, cut
into 1024 px tiles overlapping by 320 px, boxes touching an interior tile border are dropped,
a whole-image view adds only objects too large for the tiles, and class-wise NMS merges the rest.

The model file carries its own settings in the ONNX metadata (written by model_v2
scripts/build_handover.py): `pestpatrol_tile_spec` and `pestpatrol_thresholds` (per-class
confidence = the validated operating point). Ultralytics' `names` gives the classes.

Model contract (Ultralytics export, end2end=True): input `images` float32 (B, 3, H, W) RGB in
[0, 1], H and W multiples of 32; output (B, max_det, 6) = x1, y1, x2, y2, score, class in input
pixels, NMS-free.

Images are RGB uint8 arrays (H, W, 3), e.g. `np.array(PIL.Image.open(p).convert("RGB"))`.
"""

from __future__ import annotations

import ast
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

STRIDE = 32
PAD_VALUE = 114  # Ultralytics letterbox fill
COLORS = {"ST": (255, 0, 0), "OI": (133, 71, 103)}  # RGB, as in DigiAgriApp


# ---------------------------------------------------------------- tiling (= ppv2.tiling)

@dataclass(frozen=True)
class TileSpec:
    long_side: int = 3072
    tile: int = 1024
    overlap: int = 320


@dataclass(frozen=True)
class Window:
    x0: int
    y0: int
    x1: int
    y1: int


def scale_factor(w: int, h: int, long_side: int) -> float:
    return long_side / max(w, h)


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    n = math.ceil((length - overlap) / (tile - overlap))
    step = (length - tile) / (n - 1)
    return [round(i * step) for i in range(n)]


def windows(w: int, h: int, tile: int, overlap: int) -> tuple[Window, ...]:
    """Windows covering a (w, h) image; edge windows are flush with the border."""
    return tuple(Window(x, y, min(x + tile, w), min(y + tile, h))
                 for y in _starts(h, tile, overlap) for x in _starts(w, tile, overlap))


def global_view_min_side(spec: TileSpec) -> float:
    """Objects longer than this (at `long_side` scale) come from the whole-image view."""
    return spec.overlap / 2


def touches_interior_border(box: Sequence[float], win: Window, img_w: int, img_h: int, margin: float) -> bool:
    """True if a box (window coords) is within `margin` of a window edge that is not an image edge."""
    x1, y1, x2, y2 = box
    tw, th = win.x1 - win.x0, win.y1 - win.y0
    return ((win.x0 > 0 and x1 < margin) or (win.y0 > 0 and y1 < margin)
            or (win.x1 < img_w and x2 > tw - margin) or (win.y1 < img_h and y2 > th - margin))


# ---------------------------------------------------------------- model settings

@dataclass(frozen=True)
class ModelInfo:
    spec: TileSpec
    thresholds: dict[int, float]
    names: dict[int, str]


def model_info(session) -> ModelInfo:
    """Tile spec, per-class thresholds and class names from the ONNX metadata."""
    meta = session.get_modelmeta().custom_metadata_map
    missing = [k for k in ("pestpatrol_tile_spec", "pestpatrol_thresholds", "names") if k not in meta]
    if missing:
        raise ValueError(f"ONNX model lacks metadata {missing}: export it with model_v2 scripts/build_handover.py")
    names = {int(k): str(v) for k, v in ast.literal_eval(meta["names"]).items()}
    by_name = json.loads(meta["pestpatrol_thresholds"])
    by_id = {c: float(by_name[n]) for c, n in names.items()}
    return ModelInfo(TileSpec(**json.loads(meta["pestpatrol_tile_spec"])), by_id, names)


@lru_cache(maxsize=4)
def load_session(model_path: str, threads: int = 0):
    """Cached CPU session (a server would otherwise reload the model on every request).
    threads=0 lets onnxruntime use all physical cores."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------- inference

def pad_to_stride(img: np.ndarray, stride: int = STRIDE) -> tuple[np.ndarray, tuple[int, int]]:
    """Centre-pad to multiples of `stride` (Ultralytics rect letterbox at scale 1); returns (img, (left, top))."""
    h, w = img.shape[:2]
    ph, pw = (-h) % stride, (-w) % stride
    if ph == 0 and pw == 0:
        return img, (0, 0)
    top, left = ph // 2, pw // 2
    out = cv2.copyMakeBorder(img, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return out, (left, top)


def to_blob(imgs: Sequence[np.ndarray]) -> np.ndarray:
    """Same-shape RGB uint8 images -> float32 (B, 3, H, W) in [0, 1]."""
    return np.ascontiguousarray(np.stack(imgs).transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def decode(out: np.ndarray, offset: tuple[int, int], size: tuple[int, int], conf: float) -> np.ndarray:
    """One image's (max_det, 6) output -> (n, 6) [x1, y1, x2, y2, score, cls] in unpadded pixels,
    clipped to size = (w, h), score >= conf."""
    keep = out[out[:, 4] >= conf]
    boxes = keep[:, :4] - np.array([*offset, *offset], dtype=np.float32)
    w, h = size
    return np.column_stack([np.clip(boxes, 0, [w, h, w, h]), keep[:, 4:6]])


def run_batch(session, imgs: Sequence[np.ndarray], conf: float) -> list[np.ndarray]:
    """Same-shape RGB images through the session; per-image (n, 6) detections."""
    padded = [pad_to_stride(im) for im in imgs]
    out = session.run(None, {session.get_inputs()[0].name: to_blob([p for p, _ in padded])})[0]
    return [decode(o, off, (im.shape[1], im.shape[0]), conf) for o, (_, off), im in zip(out, padded, imgs)]


def nms_classwise(dets: np.ndarray, iou: float) -> np.ndarray:
    """Greedy class-wise NMS on (n, 6) rows; returns rows by descending score."""
    if len(dets) == 0:
        return dets
    d = dets[np.argsort(-dets[:, 4], kind="stable")]
    x1, y1, x2, y2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    area = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alive = np.ones(len(d), dtype=bool)
    for i in range(len(d)):
        if not alive[i]:
            continue
        rest = np.flatnonzero(alive[i + 1:]) + i + 1
        rest = rest[d[rest, 5] == d[i, 5]]
        if rest.size == 0:
            continue
        inter = (np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
                 * np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None))
        alive[rest[inter / (area[i] + area[rest] - inter + 1e-9) > iou]] = False
    return d[alive]


def _tile_dets(session, im: np.ndarray, wins: Sequence[Window], s: float, conf: float,
               batch: int, margin: float) -> list[np.ndarray]:
    H, W = im.shape[:2]
    by_shape: dict[tuple[int, int], list[Window]] = {}
    for v in wins:  # batch only same-shape crops
        by_shape.setdefault((v.x1 - v.x0, v.y1 - v.y0), []).append(v)
    found = []
    for ws in by_shape.values():
        for i in range(0, len(ws), batch):
            chunk = ws[i:i + batch]
            for v, d in zip(chunk, run_batch(session, [im[v.y0:v.y1, v.x0:v.x1] for v in chunk], conf)):
                keep = np.array([not touches_interior_border(r[:4], v, W, H, margin) for r in d], dtype=bool)
                d = d[keep.reshape(-1)]  # boolean indexing copies
                d[:, :4] = (d[:, :4] + [v.x0, v.y0, v.x0, v.y0]) / s
                found.append(d)
    return found


def predict_tiled(session, rgb: np.ndarray, spec: TileSpec, conf: float = 0.001, batch: int = 16,
                  margin: float = 4.0, nms_iou: float = 0.5) -> np.ndarray:
    """All detections (n, 6) [x1, y1, x2, y2, score, cls] with score >= conf, original pixels."""
    h, w = rgb.shape[:2]
    s = scale_factor(w, h, spec.long_side)
    im = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]
    found = _tile_dets(session, im, windows(W, H, spec.tile, spec.overlap), s, conf, batch, margin)
    g = spec.tile / max(w, h)
    gim = cv2.resize(rgb, (round(w * g), round(h * g)), interpolation=cv2.INTER_AREA)
    gd = run_batch(session, [gim], conf)[0]
    gd[:, :4] /= g
    big = global_view_min_side(spec) / s  # in original pixels
    found.append(gd[np.maximum(gd[:, 2] - gd[:, 0], gd[:, 3] - gd[:, 1]) > big])
    return nms_classwise(np.concatenate(found), nms_iou)


def apply_thresholds(dets: np.ndarray, thresholds: dict[int, float]) -> np.ndarray:
    """Keep detections at or above their class threshold."""
    thr = np.array([thresholds.get(int(c), np.inf) for c in dets[:, 5]], dtype=np.float32)
    return dets[dets[:, 4] >= thr]


def detect(session, rgb: np.ndarray) -> np.ndarray:
    """Detections at the model's validated per-class thresholds."""
    info = model_info(session)
    return apply_thresholds(predict_tiled(session, rgb, info.spec, conf=min(info.thresholds.values())),
                            info.thresholds)


def counts(dets: np.ndarray, names: dict[int, str]) -> dict[str, int]:
    return {n: int((dets[:, 5] == c).sum()) for c, n in names.items()}


# ---------------------------------------------------------------- outputs

def draw(rgb: np.ndarray, dets: np.ndarray, names: dict[int, str]) -> np.ndarray:
    """Annotated copy of an RGB image."""
    out = rgb.copy()
    k = min(out.shape[:2]) / 1000
    thick, font, ftxt = max(1, math.ceil(1.5 * k)), max(0.5, 1.1 * k), max(1, math.ceil(3 * k))
    for x1, y1, x2, y2, score, c in dets:
        name = names[int(c)]
        color = COLORS.get(name, (255, 255, 0))
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
        cv2.putText(out, f"{name}: {score:.2f}", (int(x1), max(int(y1) - 4, 0)), cv2.FONT_HERSHEY_SIMPLEX,
                    font, color, ftxt, cv2.LINE_AA)
    return out


def yolo_label_lines(dets: np.ndarray, w: int, h: int) -> list[str]:
    """'cls xc yc w h score' lines, normalised (the format DigiAgriApp writes)."""
    return [f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f} {s:.2f}"
            for x1, y1, x2, y2, s, c in dets]


def predict_annotate(session, image: np.ndarray, out_path: str, name: str) -> tuple[bytes, int, int]:
    """Detect, write YOLO labels to out_path/labels/name, return (annotated JPEG bytes, n ST, n OI)."""
    info = model_info(session)
    dets = detect(session, image)
    h, w = image.shape[:2]
    txt = os.path.join(out_path, "labels", name)
    os.makedirs(os.path.dirname(txt), exist_ok=True)
    with open(txt, "w") as f:
        f.writelines(line + "\n" for line in yolo_label_lines(dets, w, h))
    jpg = cv2.imencode(".jpg", cv2.cvtColor(draw(image, dets, info.names), cv2.COLOR_RGB2BGR))[1].tobytes()
    n = counts(dets, info.names)
    return jpg, n["ST"], n["OI"]


def onnx_insect_prediction_tiled(model_path: str, image: np.ndarray, out_path: str, name: str) -> tuple[bytes, int, int]:
    """Drop-in for DigiAgriApp's `onnx_insect_prediction(model_path, image, out_path, name)`:
    same arguments (RGB image) and return values (JPEG bytes, ST count, OI count)."""
    return predict_annotate(load_session(model_path), image, out_path, name)
