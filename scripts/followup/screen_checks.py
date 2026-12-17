"""Where the screen's count gain comes from. Post hoc: written after the result of screen_score.py was seen, not part of the selection rule.

Run from the repository root: uv run --extra analysis python scripts/followup/screen_checks.py --data <InsectDetection/data>
Original labels, v2's thresholds, 3 seeds. Relative changes of the count error per species and macro, on all 230 scans and on subsets by number of OI,
with the intervals of screen_score.rel_change (capture groups and seeds resampled).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rescore import OUT, abs_err, at, ground_truth, n_pred, n_true
from screen_score import CONTRASTS, DENSE, RECIPES, SEEDS, THR, load, rel_change
from turin_test import CLASSES, REPO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    rows = {r["image"]: r for r in csv.DictReader(open(REPO / "configs/folds.csv"))}
    names = sorted(n for n, r in rows.items() if r["holdout"] == "test")
    groups, true = np.array([rows[n]["group"] for n in names]), n_true(ground_truth(args.data), names)
    k = at([THR[c] for c in CLASSES])
    err = {r: np.stack([abs_err(n_pred(load(r, s, "march2024"), names), true, k) for s in SEEDS]) for r in RECIPES}
    dense = true[:, 1] > DENSE
    subsets = {"all scans": np.ones(len(names), bool), f"without the traps with more than {DENSE} OI": ~dense, "dense traps only": dense}
    columns = {"macro": [0, 1], **{n: [c] for c, n in CLASSES.items()}}
    out: dict[str, object] = {"dense traps": [{"image": n, "true OI": int(t), **{f"OI error {r}": err[r][:, i, 1].tolist() for r in RECIPES}}
                                              for i, (n, t) in enumerate(zip(names, true[:, 1])) if dense[i]]}
    for tag, keep in subsets.items():
        block = out[tag] = {"scans": int(keep.sum()), "insects ST, OI": true[keep].sum(0).tolist()}
        for name, cols in columns.items():
            part = {r: err[r][:, keep][:, :, cols] for r in RECIPES}
            block[name] = {"count error": {r: round(float(e.mean()), 3) for r, e in part.items()}}
            if tag != "dense traps only":  # four traps are too few for an interval
                block[name]["relative change"] = {f"{a} vs {b}": rel_change(part[a], part[b], groups[keep]) for a, b in CONTRASTS}
    gain = {r: (err["v2"] - err[r]).sum((1, 2)).mean() for r in RECIPES[1:]}
    out["share of the macro gain over v2 that comes from the dense traps"] = {
        r: round(float((err["v2"] - err[r])[:, dense].sum((1, 2)).mean() / g), 2) for r, g in gain.items()}
    (OUT / "screen_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
