"""Analyses added after the manuscript review (2026-12-17). Post hoc and exploratory: none of them was planned when the protocols were fixed.

Run from the repository root:
  uv run --extra analysis python scripts/followup/review_checks.py --data <InsectDetection/data> --turin <grouped_plit_subset>
1. Hold-out count error on the scans with more than 20 OI and on the others, at the thresholds of record.
2. Trap-level presence per species: sensitivity (at least one detection where the species is annotated), specificity (none where it is not), and the
   share of empty traps with any detection. Cross-validation at cross-fitted thresholds, hold-out at the thresholds of record.
3. Images of Dho et al.: per-species thresholds chosen on the open part (max F1, the criterion of the thresholds of record) and scored on the reserved
   part; precision, recall and count error against the threshold on the open part.
4. Hold-out at the thresholds chosen on the out-of-fold predictions of the 2023 images only (results/summary/sensitivity.json), for every retrained model.
5. Grouping audit: repeat groups, smart-trap frames, and the trap numbers (A or B and a number, e.g. A81, B104_GLUT) in the file names of Dho et al.;
   most of their names describe the content (species, number of insects, date and time) and carry no trap identifier.
Intervals: 95% percentile bootstrap over capture groups (Checola et al.) or capture days (Dho et al.), with the trained models held fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from cv_score import cut, out_of_fold, own_thresholds
from rescore import OUT, ground_truth, load_runs, n_true
from turin_test import CLASSES, N_IMAGES, REPO, TURIN, capture_day, day_bootstrap, images, measures, per_image, truth
from ppv2.metrics import Det, best_f1_threshold, operating_point

HOLDOUT = {"previous model": "Z_deployed_v8m640", "2024 recipe": "A_v8s_full1280", "YOLO26s, whole image": "B_26s_full1280",
           "v2": "D_26s_tile3072", "YOLO26l": "E_26l_tile3072", "distilled": "G_26s_tile3072_kdE"}
CV = {"2024 recipe": "A_v8s_full1280", "v2": "D_26s_tile3072"}
CROWDED = 20  # OI per scan
CURVE = np.round(np.arange(0.05, 0.61, 0.05), 2)
TRAP = re.compile(r"(?:^|[_-])([AB]\d+)(?=[_-]|$)")  # trap number before the capture date
OPEN, RESERVED = ("train", "validation"), ("test",)


def kept(preds: Mapping[str, Sequence[Det]], thr: Mapping[int, float], names: Sequence[str]) -> dict[str, list[Det]]:
    return {n: [d for d in preds.get(n, ()) if d.conf >= thr[d.cls]] for n in names}


def with_ci(stat: Callable[[np.ndarray], dict[str, float]], groups: Sequence[str]) -> dict[str, list[float]]:
    """Point estimate on all rows and 95% interval from resampling whole groups."""
    ci = day_bootstrap(stat, groups)
    return {k: [round(float(v), 3), *ci[k]] for k, v in stat(np.arange(len(groups))).items()}


def errors_stat(true: np.ndarray, pred: np.ndarray) -> Callable[[np.ndarray], dict[str, float]]:
    """Count error and bias per species over the rows i of (image, species) count arrays."""
    def stat(i: np.ndarray) -> dict[str, float]:
        d = pred[i] - true[i]
        return {**{f"MAE {n}": float(np.abs(d[:, c]).mean()) for c, n in CLASSES.items()}, **{f"bias {n}": float(d[:, c].mean()) for c, n in CLASSES.items()}}
    return stat


def paired_stat(true: np.ndarray, a: np.ndarray, b: np.ndarray) -> Callable[[np.ndarray], dict[str, float]]:
    """Count error of a minus count error of b, per species."""
    def stat(i: np.ndarray) -> dict[str, float]:
        return {f"MAE {n}": float(np.abs(a[i, c] - true[i, c]).mean() - np.abs(b[i, c] - true[i, c]).mean()) for c, n in CLASSES.items()}
    return stat


def presence_stat(true: np.ndarray, pred: np.ndarray, smart: np.ndarray) -> Callable[[np.ndarray], dict[str, float]]:
    """Trap-level presence per species and false alarms on empty traps, over the rows i; smart marks the smart-trap frames (one fixed scene)."""
    def stat(i: np.ndarray) -> dict[str, float]:
        t, p, s = true[i], pred[i], smart[i]
        out = {}
        for c, n in CLASSES.items():
            has, det = t[:, c] > 0, p[:, c] > 0
            out[f"sensitivity {n}"] = float(det[has].mean()) if has.any() else float("nan")
            out[f"specificity {n}"] = float((~det[~has]).mean()) if (~has).any() else float("nan")
        empty, alarm = t.sum(1) == 0, p.sum(1) > 0
        out["empty traps with any detection"] = float(alarm[empty].mean()) if empty.any() else float("nan")
        out["same, smart-trap frames left out"] = float(alarm[empty & ~s].mean()) if (empty & ~s).any() else float("nan")
        return out
    return stat


def holdout_checks(gt: Mapping[str, list[Det]], rows: Mapping[str, dict], runs: Mapping, thr: Mapping[str, Mapping[str, float]]) -> dict:
    test = sorted(n for n, r in rows.items() if r["holdout"] == "test")
    true, groups = n_true(gt, test), [rows[n]["group"] for n in test]
    crowded = true[:, 1] > CROWDED
    pred = {m: n_true(kept(runs[run, "holdout"], {int(c): t for c, t in thr[run].items()}, test), test) for m, run in HOLDOUT.items()}
    pred["zero counter"] = np.zeros_like(true)
    strata = {f"{crowded.sum()} scans with more than {CROWDED} OI": crowded, f"other {(~crowded).sum()} scans": ~crowded}
    out: dict = {"scans": len(test), **{k: {"scans": int(m.sum()), "ST": int(true[m, 0].sum()), "OI": int(true[m, 1].sum()),
                                           "models": {name: {k2: round(v, 3) for k2, v in errors_stat(true[m], p[m])(np.arange(m.sum())).items()}
                                                      for name, p in pred.items()}} for k, m in strata.items()}}
    other, g = ~crowded, [x for x, o in zip(groups, ~crowded) if o]
    out["v2 minus, other scans"] = {ref: with_ci(paired_stat(true[other], pred["v2"][other], pred[ref][other]), g) for ref in ("2024 recipe", "previous model", "zero counter")}
    smart = np.zeros(len(test), bool)
    out["presence"] = {m: with_ci(presence_stat(true, pred[m], smart), groups) for m in ("previous model", "2024 recipe", "v2")}
    return out


def cv_presence(gt: Mapping[str, list[Det]], rows: Mapping[str, dict]) -> dict:
    names = sorted(rows)
    fold_of, groups, true = {n: rows[n]["fold"] for n in names}, [rows[n]["group"] for n in names], n_true(gt, names)
    smart = np.array([rows[n]["source"] == "smarttrap" for n in names])
    out = {}
    for m, run in CV.items():
        p = out_of_fold(REPO / "results/runs" / run, fold_of)
        pred = n_true(cut(p, own_thresholds(p, gt, fold_of), fold_of), names)
        out[m] = with_ci(presence_stat(true, pred, smart), groups)
    has = true > 0
    return {"images": len(names), "with ST": int(has[:, 0].sum()), "with OI": int(has[:, 1].sum()), "empty": int((true.sum(1) == 0).sum()),
            "empty smart-trap frames": int(((true.sum(1) == 0) & smart).sum()), "models": out}


def thresholds_2023(gt: Mapping[str, list[Det]], rows: Mapping[str, dict], runs: Mapping, thr: Mapping[str, Mapping[str, float]], sens: Mapping) -> dict:
    test = sorted(n for n, r in rows.items() if r["holdout"] == "test")
    sub = {n: gt[n] for n in test}

    def score(run: str, t: Mapping[str, float]) -> dict[str, float]:
        ops = {n: operating_point(sub, runs[run, "holdout"], c, float(t[str(c)])) for c, n in CLASSES.items()}
        return {**{f"thresholds {n}": float(t[str(c)]) for c, n in CLASSES.items()}, **{f"MAE {n}": round(o["count_MAE"], 3) for n, o in ops.items()},
                **{f"F1 {n}": round(o["F1"], 3) for n, o in ops.items()}}
    return {m: {"of record": score(run, thr[run]), "2023 images only": score(run, sens[run]["thresholds"])} for m, run in HOLDOUT.items() if run in sens}


def external_checks(data: Path) -> dict:
    gt = {f"{s}/{p.name}": truth(p, s) for s in N_IMAGES for p in images(data, s)}
    run = json.loads((TURIN / "predictions_shipped.json").read_text())
    pred = {k: [Det(int(c), s, tuple(b)) for c, s, *b in v] for k, v in run["predictions"].items()}
    part = {name: {k: v for k, v in gt.items() if k.split("/")[0] in splits} for name, splits in (("open", OPEN), ("reserved", RESERVED))}
    released = {int(c): float(t) for c, t in run["thresholds"].items()}
    tuned = {c: float(best_f1_threshold(part["open"], {k: pred.get(k, []) for k in part["open"]}, c)) for c in CLASSES}
    res = part["reserved"]
    days = [capture_day(k.split("/")[1]) for k in res]
    a = {"released": per_image(res, pred, released), "tuned on the open part": per_image(res, pred, tuned)}
    keys = ("MAE macro", "MAE ST", "MAE OI", "bias ST", "bias OI", "F1 ST", "F1 OI", "precision ST", "precision OI", "recall ST", "recall OI")

    def pick(arr: np.ndarray) -> Callable[[np.ndarray], dict[str, float]]:
        def stat(i: np.ndarray) -> dict[str, float]:
            m = measures(arr[i])
            return {k: m[k] for k in keys}
        return stat

    def diff(i: np.ndarray) -> dict[str, float]:
        t, r = measures(a["tuned on the open part"][i]), measures(a["released"][i])
        return {k: t[k] - r[k] for k in ("MAE macro", "MAE ST", "MAE OI", "F1 ST", "F1 OI")}

    curve = {f"{t:.2f}": {k: round(v, 3) for k, v in measures(per_image(part["open"], pred, {c: float(t) for c in CLASSES})).items()
                          if k.split()[0] in ("MAE", "bias", "precision", "recall", "F1")} for t in CURVE}
    return {"thresholds": {"released": {CLASSES[c]: t for c, t in released.items()}, "tuned on the open part": {CLASSES[c]: t for c, t in tuned.items()}},
            "reserved": {"images": len(res), "capture days": len(set(days)), **{name: with_ci(pick(arr), days) for name, arr in a.items()},
                         "tuned minus released": with_ci(diff, days)},
            "open part, both species at one threshold": curve}


def trap_number(name: str) -> str | None:
    """A or B and a number in the part of the file name before the capture date, else None."""
    m = TRAP.search(re.split(r"_(?:2[56](?:0[1-9]|1[0-2])\d{2})(?=_|$)", name.rsplit(".", 1)[0])[0])
    return m.group(1) if m else None


def audit(gt: Mapping[str, list[Det]], rows: Mapping[str, dict], data: Path) -> dict:
    names = sorted(rows)
    size = Counter(rows[n]["group"] for n in names)
    smart = [n for n in names if rows[n]["source"] == "smarttrap"]
    true = n_true(gt, smart)
    ext = [(s, p.name) for s in N_IMAGES for p in images(data, s)]
    where: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for s, name in ext:
        t = trap_number(name)
        if t:
            where[t]["days"].add(capture_day(name))
            where[t]["parts"].add("reserved" if s in RESERVED else "open")
            where[t]["splits"].add(s)
    day = {s: {capture_day(n) for s2, n in ext if s2 in grp and re.search(r"\d{6}", n)} for s, grp in (("open", OPEN), ("reserved", RESERVED))}
    return {"Checola et al.": {"images": len(names), "groups": len(size), "groups with more than one image": sum(v > 1 for v in size.values()),
                               "images in them": sum(v for v in size.values() if v > 1),
                               "smart-trap frames": len(smart), "smart-trap weeks": len({rows[n]["group"] for n in smart}),
                               "smart-trap frames with ST or OI": int((true.sum(1) > 0).sum())},
            "Dho et al.": {"images": len(ext), "images with a trap number": sum(trap_number(n) is not None for _, n in ext), "trap numbers": len(where),
                           "trap numbers on more than one capture day": sorted(k for k, v in where.items() if len(v["days"]) > 1),
                           "trap numbers in both open and reserved parts": sorted(k for k, v in where.items() if len(v["parts"]) > 1),
                           "trap numbers in both training and validation": sorted(k for k, v in where.items() if {"train", "validation"} <= v["splits"]),
                           "reserved capture days also in the open part": sorted(day["reserved"] & day["open"])}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--turin", type=Path, required=True)
    args = ap.parse_args()
    rows = {r["image"]: r for r in csv.DictReader(open(REPO / "configs/folds.csv"))}
    gt, runs = ground_truth(args.data), load_runs(REPO / "results/runs")
    thr = json.loads((REPO / "results/summary/summary.json").read_text())["thresholds"]
    sens = json.loads((REPO / "results/summary/sensitivity.json").read_text())["thresholds_2023_images"]
    out = {"hold-out": holdout_checks(gt, rows, runs, thr), "cross-validation presence": cv_presence(gt, rows),
           "hold-out, thresholds from the 2023 images only": thresholds_2023(gt, rows, runs, thr, sens),
           "Dho et al.": external_checks(args.turin), "grouping audit": audit(gt, rows, args.turin)}
    (OUT / "review_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
