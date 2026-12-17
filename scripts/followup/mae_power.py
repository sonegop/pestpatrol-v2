"""Can a "10% lower macro count MAE" promotion rule be resolved with the data we have? Exploratory.

Run from the repository root: uv run --extra analysis python scripts/followup/mae_power.py --data <InsectDetection/data>
Paired image bootstrap (10,000) of the relative change in macro count MAE (mean of ST and OI) against D, on existing models.
The half-width of the interval is roughly the smallest change that one training run per split could show.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "results/summary/followup"
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from summarize import CLASSES, ground_truth, load_runs  # noqa: E402

M = {"D": "D_26s_tile3072", "E": "E_26l_tile3072", "G": "G_26s_tile3072_kdE"}
ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
gt = ground_truth(ap.parse_args().data)
rows = list(csv.DictReader(open(REPO / "configs" / "folds.csv")))
runs = load_runs(REPO / "results" / "runs")
rec = json.loads((REPO / "results" / "summary" / "summary.json").read_text())["thresholds"]
test = sorted(r["image"] for r in rows if r["holdout"] == "test")


def abs_err(preds, names, m):
    return np.array([[abs(sum(d.cls == c and d.conf >= float(rec[m][str(c)]) for d in preds.get(n, [])) - sum(d.cls == c for d in gt[n]))
                      for c in CLASSES] for n in names], dtype=float)


out = {}
for tag, names, get in (("CV out-of-fold", sorted(gt), lambda m: {n: d for (c, s), p in runs.items() if c == m and s.startswith("f") for n, d in p.items()}),
                        ("hold-out", test, lambda m: runs[(m, "holdout")])):
    err = {k: abs_err(get(m), names, m) for k, m in M.items()}
    idx = np.random.default_rng(42).integers(0, len(names), (10_000, len(names)))
    base = err["D"][idx].mean((1, 2))
    out[tag] = {"macro MAE": {k: round(float(v.mean()), 3) for k, v in err.items()}}
    for a in ("E", "G"):
        rel = err[a][idx].mean((1, 2)) / base - 1
        lo, hi = np.percentile(rel, [2.5, 97.5])
        out[tag][f"{a} vs D, relative change"] = [round(float(x), 3) for x in (err[a].mean() / err["D"].mean() - 1, lo, hi)]
(OUT / "mae_power.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
