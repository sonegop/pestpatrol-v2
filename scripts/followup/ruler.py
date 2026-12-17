"""How far can the March-2024 hold-out be trusted to rank models? Exploratory, stored predictions only.

Run from the repository root: uv run --extra analysis python scripts/followup/ruler.py --data <InsectDetection/data>
1. Scores of D, E, G with and without the 4 traps that hold most OI boxes.
2. Native image size per source (is more resolution available than the 3072 px used by v2?).
(The analysis record also scored the hold-out as if the 44 background false positives shared by D, E and G were real targets; that part needs an error profile not ported here.)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "results/summary/followup"
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from ppv2.metrics import ap_per_class, map_summary, operating_point  # noqa: E402
from summarize import CLASSES, ground_truth, load_runs  # noqa: E402

MODELS = {"D": "D_26s_tile3072", "E": "E_26l_tile3072", "G": "G_26s_tile3072_kdE"}
DENSE = {f"20240318_103558_{i}.jpg" for i in ("0017", "0015", "0082", "0083")}
ID = {v: k for k, v in CLASSES.items()}

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
data = ap.parse_args().data
rows = list(csv.DictReader(open(REPO / "configs" / "folds.csv")))
gt = ground_truth(data)
test = {r["image"] for r in rows if r["holdout"] == "test"}
hgt = {n: gt[n] for n in test}
runs = load_runs(REPO / "results" / "runs")
rec = json.loads((REPO / "results" / "summary" / "summary.json").read_text())["thresholds"]


def score(g, m):
    p, thr = runs[(m, "holdout")], {int(k): v for k, v in rec[m].items()}
    s = map_summary(ap_per_class(g, p, list(CLASSES)), CLASSES)
    op = {c: operating_point(g, p, i, thr[i]) for i, c in CLASSES.items()}
    return {**{k: round(s[k], 3) for k in ("mAP50", "mAP50_95", "AP50_ST", "AP50_OI")},
            **{f"{c}_{k}": round(op[c][k], 3) for c in op for k in ("F1", "count_MAE")}}


sizes = {}
for r in rows:
    sizes.setdefault(r["source"], []).append(max(Image.open(data / "images" / r["image"]).size))
out = {
    "as published": {k: score(hgt, m) for k, m in MODELS.items()},
    "without the 4 dense OI traps": {"n_OI_left": sum(d.cls == ID["OI"] for n, v in hgt.items() if n not in DENSE for d in v),
                                    **{k: score({n: v for n, v in hgt.items() if n not in DENSE}, m) for k, m in MODELS.items()}},
    "native long side px, median": {s: float(np.median(v)) for s, v in sizes.items()},
}
(OUT / "ruler.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
