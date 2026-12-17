"""Why v2 misses insects on the Turin images. Exploratory, open part only (train + validation); the reserved test part is not read.

Uses the stored predictions of turin_test.py, no new inference. Run from the repository root:
  uv run --extra analysis python scripts/followup/turin_errors.py --turin <grouped_plit_subset>
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from turin_test import CLASSES, OUT, TURIN, capture_day, images, truth

SPLITS = ("train", "validation")
IOUS = (0.1, 0.3, 0.5)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0.0) * max(h, 0.0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def area(b: Sequence[float]) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def matched(g: Sequence, p: Sequence, thr: float) -> list[tuple[int, int]]:
    """Greedy one-to-one matches (index in g, index in p), p in order of confidence."""
    free, out = set(range(len(g))), []
    for j in sorted(range(len(p)), key=lambda j: -p[j][1]):
        best = max(free, key=lambda i: iou(g[i].box, p[j][2:]), default=None)
        if best is not None and iou(g[best].box, p[j][2:]) >= thr:
            out.append((best, j))
            free.discard(best)
    return out


def fate(d, kept: Sequence, raw: Sequence, hit: bool) -> str:
    """What happened to one labelled insect, checked in this order."""
    over = lambda ps, t: [p for p in ps if iou(d.box, p[2:]) >= t]  # noqa: E731
    if hit:
        return "found"
    if any(p[0] != d.cls for p in over(kept, 0.5)):
        return "found as the other species"
    if any(p[0] == d.cls for p in over(kept, 0.1)):
        return "detected, box overlaps less than 0.5 or shared"
    if any(p[0] == d.cls for p in over(raw, 0.1)):
        return "seen, below the threshold"
    return "other species, weak or badly placed" if over(raw, 0.1) else "not seen at all"


def analyse(scale: str, data: Path) -> dict:
    run = json.loads((TURIN / f"predictions_{scale}.json").read_text())
    thr = {int(c): t for c, t in run["thresholds"].items()}
    fates, f1 = {n: Counter() for n in CLASSES.values()}, {n: {} for n in CLASSES.values()}
    tp, n_pred, n_true = Counter(), Counter(), Counter()
    ratio, weak, days = {n: [] for n in CLASSES.values()}, {n: [] for n in CLASSES.values()}, {}
    low = min((p[1] for v in run["predictions"].values() for p in v), default=None)
    for split in SPLITS:
        for path in images(data, split):
            raw, gt = run["predictions"][f"{split}/{path.name}"], truth(path, split)
            kept = [p for p in raw if p[1] >= thr[p[0]]]
            for c, n in CLASSES.items():
                g, p = [d for d in gt if d.cls == c], [q for q in kept if q[0] == c]
                n_pred[n] += len(p)
                n_true[n] += len(g)
                pairs = {t: matched(g, p, t) for t in IOUS}
                for t in IOUS:
                    tp[n, t] += len(pairs[t])
                ratio[n] += [area(p[j][2:]) / area(g[i].box) for i, j in pairs[0.1]]
                hits = {i for i, _ in pairs[0.5]}
                what = [fate(d, kept, raw, i in hits) for i, d in enumerate(g)]
                fates[n].update(what)
                weak[n] += [max(q[1] for q in raw if q[0] == c and iou(d.box, q[2:]) >= 0.1) for d, f in zip(g, what) if f == "seen, below the threshold"]
                row = days.setdefault(capture_day(path.name), {}).setdefault(n, [0, 0, 0])
                row[0], row[1], row[2] = row[0] + len(g), row[1] + len(p), row[2] + len(hits)
    for n in CLASSES.values():
        f1[n] = {f"IoU {t}": round(2 * tp[n, t] / (n_pred[n] + n_true[n]), 3) for t in IOUS}
    return {"lowest stored confidence": low, "labelled": dict(n_true), "counted": dict(n_pred), "F1 by matching IoU": f1,
            "labelled insects": {n: dict(c.most_common()) for n, c in fates.items()},
            "confidence of those seen below the threshold": {n: {"quartiles": [round(float(q), 3) for q in np.percentile(v, [25, 50, 75])],
                                                                  "at least 0.25": sum(x >= 0.25 for x in v), "under 0.05": sum(x < 0.05 for x in v)} for n, v in weak.items()},
            "predicted / labelled box area (quartiles)": {n: [round(float(q), 2) for q in np.percentile(v, [25, 50, 75])] for n, v in ratio.items()},
            "capture day: [labelled, counted, found]": dict(sorted(days.items()))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--turin", type=Path, required=True)
    turin = ap.parse_args().turin
    out = {s: analyse(s, turin) for s in ("shipped", "native")}
    (OUT / "turin_errors.json").write_text(json.dumps(out, indent=1))
    for s, r in out.items():
        print("==", s)
        for k, v in r.items():
            print(" ", k, ":", v if not isinstance(v, dict) else "".join(f"\n     {a}: {b}" for a, b in v.items()))
