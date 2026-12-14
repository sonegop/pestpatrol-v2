"""Detection metrics computed from stored predictions, identical for every model family.

AP follows the Ultralytics definition (101-point interpolated precision envelope, trapezoid
integration) so numbers are comparable with Checola et al. 2024; matching is COCO-style
(predictions in descending confidence, each to the best unmatched same-class GT).
Boxes are (x1, y1, x2, y2) in original-image pixels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 in some containers


@dataclass(frozen=True)
class Det:
    cls: int
    conf: float
    box: tuple[float, float, float, float]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match_image(gt: np.ndarray, pred: np.ndarray, conf: np.ndarray, thr: float) -> np.ndarray:
    """True-positive flag per prediction (same class assumed), greedy by confidence."""
    tp = np.zeros(len(pred), dtype=bool)
    if len(gt) == 0 or len(pred) == 0:
        return tp
    ious = iou_matrix(pred, gt)
    taken = np.zeros(len(gt), dtype=bool)
    for i in np.argsort(-conf, kind="stable"):
        cand = np.where(~taken & (ious[i] >= thr), ious[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= 0:
            taken[j] = True
            tp[i] = True
    return tp


def average_precision(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    """Ultralytics-style AP from per-prediction TP flags (pooled over images)."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tpc = np.cumsum(tp[order])
    fpc = np.cumsum(~tp[order])
    recall = tpc / n_gt
    precision = tpc / (tpc + fpc)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapezoid(np.interp(x, mrec, mpre), x))


def _arrays(dets: Sequence[Det], cls: int, min_conf: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    sel = [d for d in dets if d.cls == cls and d.conf >= min_conf]
    return (np.array([d.box for d in sel], dtype=float).reshape(-1, 4),
            np.array([d.conf for d in sel], dtype=float))


def ap_per_class(gts: Mapping[str, Sequence[Det]], preds: Mapping[str, Sequence[Det]],
                 classes: Sequence[int]) -> dict[int, np.ndarray]:
    """AP at each IoU threshold (array of 10) per class, over the images in `gts`."""
    out = {}
    for c in classes:
        flags = {t: [] for t in range(len(IOU_THRESHOLDS))}
        confs, n_gt = [], 0
        for name, g in gts.items():
            gb, _ = _arrays(g, c)
            pb, pc = _arrays(preds.get(name, ()), c)
            n_gt += len(gb)
            confs.append(pc)
            for t, thr in enumerate(IOU_THRESHOLDS):
                flags[t].append(match_image(gb, pb, pc, thr))
        conf = np.concatenate(confs) if confs else np.zeros(0)
        out[c] = np.array([average_precision(np.concatenate(flags[t]), conf, n_gt)
                           for t in range(len(IOU_THRESHOLDS))])
    return out


def map_summary(ap: Mapping[int, np.ndarray], names: Mapping[int, str]) -> dict:
    valid = [v for v in ap.values() if not np.isnan(v[0])]
    return dict(
        mAP50=float(np.mean([v[0] for v in valid])) if valid else float("nan"),
        mAP75=float(np.mean([v[5] for v in valid])) if valid else float("nan"),
        mAP50_95=float(np.mean([v.mean() for v in valid])) if valid else float("nan"),
        **{f"AP50_{names[c]}": float(v[0]) for c, v in ap.items()},
        **{f"AP50_95_{names[c]}": float(v.mean()) for c, v in ap.items()},
    )


def operating_point(gts: Mapping[str, Sequence[Det]], preds: Mapping[str, Sequence[Det]],
                    cls: int, conf_thr: float, iou_thr: float = 0.5) -> dict:
    """P/R/F1 at IoU>=iou_thr, per-image count error, false positives on empty images."""
    tp = fp = fn = 0
    abs_err, signed_err, fp_on_empty, n_empty = [], [], 0, 0
    for name, g in gts.items():
        gb, _ = _arrays(g, cls)
        pb, pc = _arrays(preds.get(name, ()), cls, conf_thr)
        m = match_image(gb, pb, pc, iou_thr)
        tp, fp, fn = tp + int(m.sum()), fp + int((~m).sum()), fn + len(gb) - int(m.sum())
        abs_err.append(abs(len(pb) - len(gb)))
        signed_err.append(len(pb) - len(gb))
        if len(g) == 0:
            n_empty += 1
            fp_on_empty += len(pb)
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if tp else 0.0
    return dict(P=p, R=r, F1=f1, TP=tp, FP=fp, FN=fn,
                count_MAE=float(np.mean(abs_err)) if abs_err else float("nan"),
                count_bias=float(np.mean(signed_err)) if signed_err else float("nan"),
                FP_per_empty_image=fp_on_empty / n_empty if n_empty else float("nan"))


def best_f1_threshold(gts: Mapping[str, Sequence[Det]], preds: Mapping[str, Sequence[Det]],
                      cls: int, grid: Sequence[float] = tuple(np.round(np.arange(0.05, 0.96, 0.05), 2))) -> float:
    """Confidence threshold maximising F1 (ties -> lower threshold). Use on CV out-of-fold predictions only."""
    scores = [(operating_point(gts, preds, cls, t)["F1"], -t) for t in grid]
    return -max(scores)[1]
