"""Sensitivity checks for the preprint, from stored predictions (no retraining).

1. Hold-out operating point with thresholds chosen on the 2023 images only: max-F1 on the out-of-fold
   predictions of those images (the March-2024 scans excluded from the selection set). Not fully blind:
   the CV models that produced those predictions were trained on folds that include March-2024 scans.
   The analysis of record pools all 615 images, which include the 230 hold-out scans.
2. Paired CV intervals with the Nadeau-Bengio correction for overlapping training sets
   (variance factor 1/k + n_test/n_train instead of 1/k), for the stored contrasts plus tiles vs whole
   image with the same detector (YOLO26s) on the folds where both ran.

  python scripts/paper_sensitivity.py --runs outputs/runs --data <InsectDetection/data> \
      --folds configs/folds.csv --summary outputs/summary/summary.json --out outputs/summary/sensitivity.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ppv2.metrics import best_f1_threshold  # noqa: E402
from summarize import CLASSES, ground_truth, load_runs, op_block  # noqa: E402

HOLDOUT_SOURCE = "scan_2024"
EXTRA_CONTRAST = ("D_26s_tile3072", "B_26s_full1280")  # same detector, tiles vs whole image


def corrected_interval(d: np.ndarray, test_train_ratio: float) -> tuple[float, float, float]:
    k = len(d)
    se = np.sqrt((1 / k + test_train_ratio) * d.var(ddof=1))
    half = stats.t.ppf(0.975, k - 1) * se
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    s = json.loads(args.summary.read_text())
    rows = list(csv.DictReader(open(args.folds)))
    source_of = {r["image"]: r["source"] for r in rows}
    fold_n = Counter(r["fold"] for r in rows)
    gt = ground_truth(args.data)
    runs = load_runs(args.runs)

    thr2023 = {}
    for c in sorted({c for c, sp in runs if sp == "holdout"} & {c for c, sp in runs if sp.startswith("f")}):
        oof = {n: d for (cc, sp), p in runs.items() if cc == c and sp.startswith("f")
               for n, d in p.items() if source_of[n] != HOLDOUT_SOURCE}
        thr = {k: best_f1_threshold({n: gt[n] for n in oof}, oof, k) for k in CLASSES}
        preds = runs[(c, "holdout")]
        g = {n: v for n, v in gt.items() if n in preds or source_of[n] == HOLDOUT_SOURCE}
        thr2023[c] = {"n_oof_images": len(oof), "thresholds": thr, "record_thresholds": s["thresholds"].get(c),
                    "holdout": op_block(g, preds, thr)}

    contrasts = {name: p["folds"] for name, p in s["paired"].items()}
    a, b = EXTRA_CONTRAST
    contrasts[f"{a} - {b}"] = sorted({k.split("|")[1] for k in s["cv"] if k.startswith(f"{a}|")}
                                     & {k.split("|")[1] for k in s["cv"] if k.startswith(f"{b}|")}, key=lambda f: int(f[1:]))
    corrected = {}
    for name, folds in contrasts.items():
        a, b = name.split(" - ")
        ratio = float(np.mean([fold_n[f[1:]] / (len(rows) - fold_n[f[1:]]) for f in folds]))
        corrected[name] = {"folds": folds, "test_train_ratio": ratio}
        for m in ("mAP50", "mAP50_95"):
            d = np.array([s["cv"][f"{a}|{f}"][m] - s["cv"][f"{b}|{f}"][m] for f in folds])
            if name in s["paired"] and not np.isclose(d.mean(), s["paired"][name][m][0]):
                raise ValueError(f"{name} {m}: per-fold mean {d.mean()} != stored {s['paired'][name][m][0]}")
            corrected[name][m] = corrected_interval(d, ratio)
            corrected[name][f"{m}_uncorrected"] = corrected_interval(d, 0.0)
            corrected[name][f"{m}_per_fold"] = [float(x) for x in d]

    out = {"thresholds_2023_images": thr2023, "corrected_paired": corrected}
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
