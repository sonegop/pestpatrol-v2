"""Count error of the stored models on the original labels and on the labels corrected by the review. No training.

Run from the repository root: uv run --extra analysis python scripts/followup/rescore.py --data <InsectDetection/data>
Three label sets: original; corrected, undecided answers left as they were labelled; corrected, undecided answers resolved as suggested.
The last two bracket the truth for the reviewed labels only: labels on which the models do not contradict the annotation were not reviewed.
Primary measure: mean absolute count error per image (MAE), per species and macro, at the thresholds of record.
Count-based thresholds: per-species threshold that minimises MAE on out-of-fold predictions. CV: chosen on the other nine folds.
Hold-out: chosen on the 2023 images only (the CV models behind those predictions were partly trained on March-2024 scans).
Intervals: paired image bootstrap (10,000), one training run per model. Exploratory.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FOLLOWUP, OUT = REPO / "results/followup", REPO / "results/summary/followup"
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from ppv2.metrics import Det, ap_per_class, map_summary, operating_point  # noqa: E402
from summarize import CLASSES, ground_truth, load_runs  # noqa: E402

M = {"A 2024 recipe": "A_v8s_full1280", "D v2": "D_26s_tile3072", "E YOLO26l": "E_26l_tile3072", "G distilled": "G_26s_tile3072_kdE"}
ID = {v: k for k, v in CLASSES.items()}
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def corrected(gt: dict, review: dict, undecided: str) -> dict:
    """New label set; `undecided` is "keep" (as labelled) or "suggestion". The input is not modified."""
    out = {n: list(v) for n, v in gt.items()}
    for r in review.values():
        final = r["final"]
        if final == "unsure":
            final = r["current"] if undecided == "keep" else r["suggestion"]
        if r["current"]:
            hit = [k for k, d in enumerate(out[r["image"]]) if max(abs(a - b) for a, b in zip(d.box, r["current"]["box"])) < 0.5]
            if len(hit) != 1:
                raise ValueError(f"label not found once: {r['image']} {r['current']['box']}")
            del out[r["image"]][hit[0]]
        if final:
            out[r["image"]].append(Det(ID[final["cls"]], 1.0, tuple(final["box"])))
    return out


def n_true(gt: dict, names: list) -> np.ndarray:
    return np.array([[sum(d.cls == c for d in gt[n]) for c in CLASSES] for n in names])


def n_pred(preds: dict, names: list) -> np.ndarray:
    """Counts per image, class and threshold of GRID."""
    return np.array([[[sum(d.cls == c and d.conf >= t for d in preds.get(n, ())) for t in GRID] for c in CLASSES] for n in names])


def at(thr) -> np.ndarray:
    return np.array([int(np.argmin(abs(GRID - t))) for t in thr])


def abs_err(pred: np.ndarray, true: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.abs(np.stack([pred[:, c, k[c]] for c in range(2)], 1) - true).astype(float)


def best_mae(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.abs(pred - true[:, :, None]).mean(0).argmin(1)


def rel_change(a: np.ndarray, b: np.ndarray, seed: int = 42) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(a), (10_000, len(a)))
    lo, hi = np.percentile(a[idx].mean((1, 2)) / b[idx].mean((1, 2)) - 1, [2.5, 97.5])
    return [round(float(v), 3) for v in (a.mean() / b.mean() - 1, lo, hi)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    gt = ground_truth(args.data)
    review = json.loads((FOLLOWUP / "label_review.json").read_text())
    rows = {r["image"]: r for r in csv.DictReader(open(REPO / "configs" / "folds.csv"))}
    runs = load_runs(REPO / "results" / "runs")
    rec = json.loads((REPO / "results/summary/summary.json").read_text())["thresholds"]
    thr = {m: at([rec[r][str(c)] for c in CLASSES]) for m, r in M.items()}
    oof = {m: {n: d for (c, s), p in runs.items() if c == r and s.startswith("f") for n, d in p.items()} for m, r in M.items()}
    hold = {m: runs[(r, "holdout")] for m, r in M.items()}
    alln, test = sorted(gt), sorted(n for n, r in rows.items() if r["holdout"] == "test")
    old = [n for n in alln if rows[n]["holdout"] == "train"]
    sets = {"original": gt, "corrected, undecided left out": corrected(gt, review, "keep"), "corrected, undecided counted": corrected(gt, review, "suggestion")}

    out: dict = {"labels": {k: dict(zip(CLASSES.values(), n_true(g, alln).sum(0).tolist())) for k, g in sets.items()},
                 "labels on hold-out": {k: dict(zip(CLASSES.values(), n_true(g, test).sum(0).tolist())) for k, g in sets.items()}}
    for tag, names, preds in (("CV", alln, oof), ("hold-out", test, hold)):
        np_ = {m: n_pred(p, names) for m, p in preds.items()}
        for sname, g in sets.items():
            true, err = n_true(g, names), {}
            res = out.setdefault(f"{tag} | {sname}", {})
            sub = {n: g[n] for n in names}
            empty = true.sum(1) == 0
            for m in M:
                err[m] = abs_err(np_[m], true, thr[m])
                o = {c: operating_point(sub, preds[m], i, float(GRID[thr[m][i]])) for i, c in CLASSES.items()}
                s = map_summary(ap_per_class(sub, preds[m], list(CLASSES)), CLASSES)
                res[m] = {"MAE ST": round(err[m][:, 0].mean(), 3), "MAE OI": round(err[m][:, 1].mean(), 3), "MAE macro": round(err[m].mean(), 3),
                          "F1 ST": round(o["ST"]["F1"], 3), "F1 OI": round(o["OI"]["F1"], 3), "bias ST": round(o["ST"]["count_bias"], 3), "bias OI": round(o["OI"]["count_bias"], 3),
                          "false per empty image": [round(float(v), 2) for v in err[m][empty].mean(0)], "mAP50": round(s["mAP50"], 3)}
            for m in M:
                if m != "D v2":
                    res[m]["macro MAE vs v2"] = rel_change(err[m], err["D v2"])
            # count-based thresholds for v2
            if tag == "CV":
                fold = np.array([rows[n]["fold"] for n in names])
                tuned, chosen = np.zeros_like(err["D v2"]), []
                for f in sorted(set(fold)):
                    k = best_mae(np_["D v2"][fold != f], true[fold != f])
                    tuned[fold == f] = abs_err(np_["D v2"][fold == f], true[fold == f], k)
                    chosen.append(GRID[k].tolist())
            else:
                k = best_mae(n_pred(oof["D v2"], old), n_true(g, old))
                tuned, chosen = abs_err(np_["D v2"], true, k), [GRID[k].tolist()]
            res["D v2, count-based thresholds"] = {"MAE ST": round(tuned[:, 0].mean(), 3), "MAE OI": round(tuned[:, 1].mean(), 3), "MAE macro": round(tuned.mean(), 3),
                                                   "macro MAE vs v2": rel_change(tuned, err["D v2"]), "thresholds ST, OI": [list(x) for x in sorted({tuple(c) for c in chosen})]}
    (OUT / "rescore.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k)
        for m, x in v.items():
            print("   ", m, json.dumps(x))


if __name__ == "__main__":
    main()
