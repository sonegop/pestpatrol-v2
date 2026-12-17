"""Score the cross-validation of turns against v2 and apply its decision rule. Written and committed before any run finished.

Run from the repository root (predictions in results/followup/cv; v2 seed 42 in results/runs):
  uv run --extra analysis python scripts/followup/cv_score.py --data <InsectDetection/data>
Primary: mean absolute count error per image, mean of ST and OI, on the out-of-fold predictions of all 615 images, original labels, mean of 2 seeds.
Thresholds: every run uses its own, chosen for each fold on the other nine folds (max F1 per species, the paper's criterion). v2's thresholds (0.60, 0.55) are
reported beside it, not used in the rule: they were chosen on v2's seed-42 predictions of these same images, which favours v2.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from rescore import FOLLOWUP, OUT, corrected, ground_truth, n_true
from screen_score import MAX_SPECIES_LOSS, THR, rel_change, spread
from turin_test import CLASSES, REPO
from ppv2.metrics import Det, ap_per_class, best_f1_threshold, map_summary, operating_point  # on the path through rescore

NEW = FOLLOWUP / "cv"
RUNS = {("v2", 42): REPO / "results/runs/D_26s_tile3072", ("v2", 43): NEW / "v2_s43", ("turns", 42): NEW / "turns_s42", ("turns", 43): NEW / "turns_s43"}
RECIPES, SEEDS, FOLDS = ("v2", "turns"), (42, 43), range(1, 11)
VERY_DENSE, MAX_F1_LOSS = 50, 0.01  # more than 50 OI: the 4 traps that gave two thirds of the gain in the screen


def out_of_fold(run: Path, fold_of: Mapping[str, str]) -> dict[str, list[Det]]:
    """Predictions of the ten fold models, each on its own test images. Fails if an image is missing or comes from a model that saw it."""
    out: dict[str, list[Det]] = {}
    for k in FOLDS:
        d = json.loads((run / f"f{k}/predictions.json").read_text())
        if set(d) != {n for n, f in fold_of.items() if f == str(k)}:
            raise ValueError(f"{run.name} f{k}: predictions do not match the test images of the fold")
        out |= {n: [Det(int(c), s, tuple(b)) for c, s, *b in v] for n, v in d.items()}
    return out


def own_thresholds(preds: Mapping[str, list[Det]], gt: Mapping[str, list[Det]], fold_of: Mapping[str, str]) -> dict[str, dict[int, float]]:
    """fold -> thresholds per species, chosen on the images of the other nine folds."""
    rest = {str(k): [n for n in gt if fold_of[n] != str(k)] for k in FOLDS}
    return {k: {c: best_f1_threshold({n: gt[n] for n in names}, {n: preds[n] for n in names}, c) for c in CLASSES} for k, names in rest.items()}


def cut(preds: Mapping[str, list[Det]], thr: Mapping[str, Mapping[int, float]], fold_of: Mapping[str, str]) -> dict[str, list[Det]]:
    """Detections at or above the thresholds of the fold of each image."""
    return {n: [d for d in v if d.conf >= thr[fold_of[n]][d.cls]] for n, v in preds.items()}


def rule(change: list[float], sparse_change: float, mae: Mapping[str, np.ndarray], false: Mapping[str, np.ndarray], f1: Mapping[str, np.ndarray]) -> dict[str, bool]:
    """mae, false, f1: recipe -> (seed, species). turns replaces v2's recipe only if all six hold."""
    new, old = mae["turns"], mae["v2"]
    return {"95% interval of the change in count error below 0": bool(change[2] < 0),
            "every seed below the v2 mean": bool((new.mean(1) < old.mean()).all()),
            f"count error also lower without the traps with more than {VERY_DENSE} OI": bool(sparse_change < 0),
            "neither species more than 5% worse": bool((new.mean(0) <= MAX_SPECIES_LOSS * old.mean(0)).all()),
            "false detections on empty traps within the range of v2": bool((false["turns"].mean(0) <= false["v2"].max(0)).all()),
            "F1 of neither species more than 0.01 lower": bool((f1["turns"].mean(0) >= f1["v2"].mean(0) - MAX_F1_LOSS).all())}


def score(kept: Mapping[tuple[str, int], dict[str, list[Det]]], gt: Mapping[str, list[Det]], names: list[str], groups: np.ndarray, source: np.ndarray) -> dict[str, object]:
    """All measures for detections already cut at their thresholds."""
    true = n_true(gt, names)
    err = {r: np.stack([np.abs(n_true(kept[r, s], names) - true).astype(float) for s in SEEDS]) for r in RECIPES}
    op = {r: [[operating_point(gt, kept[r, s], c, 0.0) for c in CLASSES] for s in SEEDS] for r in RECIPES}
    empty, few = true.sum(1) == 0, true[:, 1] <= VERY_DENSE
    mae, false = {r: e.mean(1) for r, e in err.items()}, {r: e[:, empty].mean(1) for r, e in err.items()}
    f1, bias = ({r: np.array([[o[key] for o in seed] for seed in v]) for r, v in op.items()} for key in ("F1", "count_bias"))

    def change(keep: np.ndarray, cols: list[int]) -> dict[str, object]:
        a, b = (err[r][:, keep][:, :, cols] for r in ("turns", "v2"))
        return {"v2": round(float(b.mean()), 3), "turns": round(float(a.mean()), 3), "relative change": rel_change(a, b, groups[keep])}

    columns, every = {"macro": [0, 1], "ST": [0], "OI": [1]}, np.ones(len(names), bool)
    all_images, without = ({c: change(keep, cols) for c, cols in columns.items()} for keep in (every, few))
    sparse = err["turns"][:, few].mean() / err["v2"][:, few].mean() - 1
    return {"recipes": {r: {"MAE macro": spread(mae[r].mean(1)), **{f"{label} {n}": spread(v[r][:, c]) for label, v in (("MAE", mae), ("bias", bias), ("F1", f1), ("false per empty trap,", false))
                                                                  for c, n in CLASSES.items()}} for r in RECIPES},
            "count error, all images": all_images, f"count error without the {int((~few).sum())} traps with more than {VERY_DENSE} OI": without,
            "macro count error by image source (exploratory)": {s: {"images": int((source == s).sum()), **{r: round(float(err[r][:, source == s].mean()), 3) for r in RECIPES}}
                                                                for s in sorted(set(source))},
            "decision rule": rule(all_images["macro"]["relative change"], float(sparse), mae, false, f1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    rows = {r["image"]: r for r in csv.DictReader(open(REPO / "configs/folds.csv"))}
    names, fold_of = sorted(rows), {n: r["fold"] for n, r in rows.items()}
    groups, source = np.array([rows[n]["group"] for n in names]), np.array([rows[n]["source"] for n in names])
    gt, review = ground_truth(args.data), json.loads((FOLLOWUP / "label_review.json").read_text())
    preds, out = {q: out_of_fold(p, fold_of) for q, p in RUNS.items()}, {}
    fixed = {str(k): THR for k in FOLDS}
    for tag, g in (("original labels", gt), ("corrected labels, undecided left out", corrected(gt, review, "keep"))):
        own = {q: own_thresholds(p, g, fold_of) for q, p in preds.items()}
        ap50 = {r: spread([map_summary(ap_per_class(g, preds[r, s], list(CLASSES)), CLASSES)["mAP50"] for s in SEEDS]) for r in RECIPES}
        out[tag] = {"mAP50, pooled folds": ap50,
                    "own thresholds": {**score({q: cut(p, own[q], fold_of) for q, p in preds.items()}, g, names, groups, source),
                                       "thresholds ST, OI by fold": {f"{r} s{s}": [list(v.values()) for v in own[r, s].values()] for r, s in own}},
                    "thresholds of v2 (beside, not in the rule)": score({q: cut(p, fixed, fold_of) for q, p in preds.items()}, g, names, groups, source)}
    out["turns replaces v2's recipe"] = all(out["original labels"]["own thresholds"]["decision rule"].values())
    (OUT / "cv_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
