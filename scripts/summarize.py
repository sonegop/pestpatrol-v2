"""Score every completed run from its stored predictions and compare candidates.

  python scripts/summarize.py --runs outputs/runs --data <dir with images/ labels/> \
      --folds configs/folds.csv --reference A_v8s_full1280 --out outputs/summary \
      [--contrast F_26s_tile3072_kdE:D_26s_tile3072 ...]

- CV: metrics per fold; per candidate mean +- SD and the paired difference to the reference on
  the folds both have (mean, 95% t-interval); each --contrast X:Y adds the paired X - Y.
- Operating point: per-class confidence threshold maximising F1 on the pooled out-of-fold CV
  predictions of that candidate; applied unchanged to its hold-out predictions.
- Hold-out (2023 -> March-2024 scans): metrics at that threshold (fixed 0.25 if no CV yet).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.dataset import CLASSES, read_items  # noqa: E402
from ppv2.metrics import Det, ap_per_class, best_f1_threshold, map_summary, operating_point  # noqa: E402
from ppv2.predict import dets_from_json  # noqa: E402

FALLBACK_CONF = 0.25  # PestPatrolApp default, used only when no CV threshold exists


def ground_truth(data: Path) -> dict[str, list[Det]]:
    out = {}
    for it in read_items(data / "images", data / "labels"):
        w, h = Image.open(data / "images" / it.name).size
        out[it.name] = [Det(lb.cls, 1.0, ((lb.xc - lb.w / 2) * w, (lb.yc - lb.h / 2) * h,
                                         (lb.xc + lb.w / 2) * w, (lb.yc + lb.h / 2) * h)) for lb in it.labels]
    return out


def load_runs(root: Path) -> dict[tuple[str, str], dict]:
    runs = {}
    for m in sorted(root.glob("*/*/manifest.json")):
        p = m.parent / "predictions.json"
        if p.exists():
            runs[(m.parent.parent.name, m.parent.name)] = dets_from_json(json.load(open(p)))
    return runs


def paired(a: list[float], b: list[float]) -> tuple[float, float, float]:
    d = np.array(a) - np.array(b)
    if len(d) < 2:
        return float(d.mean()) if len(d) else float("nan"), float("nan"), float("nan")
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def op_block(gts, preds, thr: dict[int, float]) -> dict:
    out = {}
    for c, name in CLASSES.items():
        o = operating_point(gts, preds, c, thr[c])
        out.update({f"{name}_{k}": o[k] for k in ("F1", "P", "R", "count_MAE", "count_bias", "FP_per_empty_image")})
        out[f"{name}_conf"] = thr[c]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--reference", default="A_v8s_full1280")
    ap.add_argument("--contrast", action="append", default=[], metavar="X:Y",
                    help="extra paired contrast X - Y on shared folds (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gt = ground_truth(args.data)
    rows = list(csv.DictReader(open(args.folds)))
    fold_of = {r["image"]: r["fold"] for r in rows}
    source_of = {r["image"]: r["source"] for r in rows}
    runs = load_runs(args.runs)
    cands = sorted({c for c, _ in runs})
    args.out.mkdir(parents=True, exist_ok=True)

    # --- CV per fold
    cv = {}
    for (c, s), preds in runs.items():
        if not s.startswith("f"):
            continue
        g = {n: v for n, v in gt.items() if fold_of[n] == s[1:]}
        cv[(c, s)] = map_summary(ap_per_class(g, preds, list(CLASSES)), CLASSES)

    # --- operating thresholds from pooled out-of-fold predictions
    thr, oof_op = {}, {}
    for c in cands:
        oof = {n: d for (cc, s), p in runs.items() if cc == c and s.startswith("f") for n, d in p.items()}
        if oof:
            g = {n: gt[n] for n in oof}
            thr[c] = {k: best_f1_threshold(g, oof, k) for k in CLASSES}
            oof_op[c] = op_block(g, oof, thr[c])
        else:
            thr[c] = {k: FALLBACK_CONF for k in CLASSES}

    # --- hold-out
    hold = {}
    for (c, s), preds in runs.items():
        if s != "holdout":
            continue
        g = {n: v for n, v in gt.items() if n in preds or source_of[n] == "scan_2024"}
        hold[c] = {**map_summary(ap_per_class(g, preds, list(CLASSES)), CLASSES), **op_block(g, preds, thr[c])}

    keys = ["mAP50", "mAP50_95", "mAP75", "AP50_ST", "AP50_OI"]
    lines = ["# model_v2 benchmark summary", ""]
    lines += ["## Grouped CV (test fold = held-out images)", "",
              "| candidate | folds | " + " | ".join(f"{k} mean ± SD" for k in keys) + " |",
              "|---|---|" + "---|" * len(keys)]
    for c in cands:
        fs = sorted(s for cc, s in cv if cc == c)
        if not fs:
            continue
        vals = {k: [cv[(c, s)][k] for s in fs] for k in keys}
        lines.append(f"| {c} | {len(fs)} | " + " | ".join(
            f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.3f}" for v in vals.values()) + " |")
    contrasts = [(c, args.reference) for c in cands if c != args.reference]
    contrasts += [tuple(x.split(":", 1)) for x in args.contrast]
    lines += ["", "### Paired differences (same folds; 95% t-interval)", "",
              "| contrast | folds | Δ mAP50 | Δ mAP50-95 |", "|---|---|---|---|"]
    diffs = {}
    for a, b in contrasts:
        fs = sorted(s for cc, s in cv if cc == a and (b, s) in cv)
        if not fs:
            continue
        d50 = paired([cv[(a, s)]["mAP50"] for s in fs], [cv[(b, s)]["mAP50"] for s in fs])
        d95 = paired([cv[(a, s)]["mAP50_95"] for s in fs], [cv[(b, s)]["mAP50_95"] for s in fs])
        diffs[f"{a} - {b}"] = dict(folds=fs, mAP50=d50, mAP50_95=d95)
        lines.append(f"| {a} − {b} | {len(fs)} | {d50[0]:+.3f} [{d50[1]:+.3f}, {d50[2]:+.3f}] | "
                     f"{d95[0]:+.3f} [{d95[1]:+.3f}, {d95[2]:+.3f}] |")
    lines += ["", "### Operating point on pooled out-of-fold predictions (threshold = max F1 per class)", "",
              "| candidate | ST conf | ST F1 | ST count MAE | OI conf | OI F1 | OI count MAE | ST FP / empty trap | OI FP / empty trap |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c, o in oof_op.items():
        lines.append(f"| {c} | {o['ST_conf']:.2f} | {o['ST_F1']:.3f} | {o['ST_count_MAE']:.2f} | {o['OI_conf']:.2f} | "
                     f"{o['OI_F1']:.3f} | {o['OI_count_MAE']:.2f} | {o['ST_FP_per_empty_image']:.2f} | {o['OI_FP_per_empty_image']:.2f} |")
    lines += ["", "## Temporal hold-out: trained on 2023 images, tested on the 230 March-2024 scans", "",
              "| model | mAP50 | mAP50-95 | AP50 ST | AP50 OI | ST F1 | OI F1 | ST count MAE | OI count MAE | conf ST/OI |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c, h in sorted(hold.items()):
        lines.append(f"| {c} | {h['mAP50']:.3f} | {h['mAP50_95']:.3f} | {h['AP50_ST']:.3f} | {h['AP50_OI']:.3f} | "
                     f"{h['ST_F1']:.3f} | {h['OI_F1']:.3f} | {h['ST_count_MAE']:.2f} | {h['OI_count_MAE']:.2f} | "
                     f"{h['ST_conf']:.2f}/{h['OI_conf']:.2f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    json.dump(dict(cv={f"{c}|{s}": v for (c, s), v in cv.items()}, paired=diffs, thresholds=thr, oof=oof_op,
                   holdout=hold),
              open(args.out / "summary.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
