"""Operating numbers of the stored cross-validation models at cross-fitted thresholds. Post hoc (2026-12-17), exploratory.

Run from the repository root: uv run --extra analysis python scripts/followup/cv_models.py --data <InsectDetection/data>
The first version reported out-of-fold F1 and count error at thresholds tuned on the same predictions (optimistic). Here each fold's thresholds are
chosen on the other nine folds (max F1 per species, as in cv_score.py), for the four models run on all ten folds, seed 42, original labels.
Relative changes of the macro count error against v2: 95% interval from resampling capture groups (one training run per model, so no seed part).
Hold-out: the same changes for the models trained on the 2023 images, at the thresholds of record (as in the first version), with the same intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from cv_score import cut, out_of_fold, own_thresholds
from rescore import OUT, ground_truth, load_runs, n_true
from screen_score import rel_change
from turin_test import CLASSES, REPO
from ppv2.metrics import Det, operating_point  # on the path through rescore

MODELS = {"2024 recipe": "A_v8s_full1280", "v2": "D_26s_tile3072", "YOLO26l": "E_26l_tile3072", "distilled": "G_26s_tile3072_kdE"}


def measures(kept: Mapping[str, list[Det]], gt: Mapping[str, list[Det]], names: list[str]) -> tuple[dict[str, float], np.ndarray]:
    """Count error, F1, bias and false detections per empty trap for detections already cut at their thresholds; also the (image, species) errors."""
    true, sub = n_true(gt, names), {n: gt[n] for n in names}
    err = np.abs(n_true(kept, names) - true).astype(float)
    empty = true.sum(1) == 0
    op = {c: operating_point(sub, kept, c, 0.0) for c in CLASSES}
    out = {"MAE macro": err.mean()}
    for c, n in CLASSES.items():
        out |= {f"MAE {n}": err[:, c].mean(), f"F1 {n}": op[c]["F1"], f"bias {n}": op[c]["count_bias"], f"false {n} per empty trap": err[empty, c].mean()}
    return {k: round(float(v), 3) for k, v in out.items()}, err[None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    rows = {r["image"]: r for r in csv.DictReader(open(REPO / "configs/folds.csv"))}
    names, fold_of = sorted(rows), {n: r["fold"] for n, r in rows.items()}
    groups, gt = np.array([rows[n]["group"] for n in names]), ground_truth(args.data)
    preds = {m: out_of_fold(REPO / "results/runs" / run, fold_of) for m, run in MODELS.items()}
    thr = {m: own_thresholds(p, gt, fold_of) for m, p in preds.items()}
    scored = {m: measures(cut(p, thr[m], fold_of), gt, names) for m, p in preds.items()}
    record = json.loads((REPO / "results/summary/summary.json").read_text())["thresholds"]
    test = [n for n in names if rows[n]["holdout"] == "test"]
    runs, in_test = load_runs(REPO / "results/runs"), {n: "test" for n in test}
    hold = {m: measures(cut(runs[run, "holdout"], {"test": {int(c): t for c, t in record[run].items()}}, in_test), gt, test) for m, run in MODELS.items()}
    out = {"images": len(names), "empty traps": int((n_true(gt, names).sum(1) == 0).sum()),
           "models": {m: {**s, "thresholds ST, OI by fold": [list(v.values()) for v in thr[m].values()]} for m, (s, _) in scored.items()},
           "relative change of the macro count error against v2": {m: rel_change(scored[m][1], scored["v2"][1], groups) for m in MODELS if m != "v2"},
           "hold-out, thresholds of record": {"images": len(test), "models": {m: s for m, (s, _) in hold.items()},
                                              "relative change of the macro count error against v2": {
                                                  m: rel_change(hold[m][1], hold["v2"][1], np.array([rows[n]["group"] for n in test])) for m in MODELS if m != "v2"}}}
    (OUT / "cv_models.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
