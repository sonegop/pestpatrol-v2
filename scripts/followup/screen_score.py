"""Score the training screen and apply its selection rule. Written and committed before any run finished.

Run from the repository root (predictions in results/followup/screen):
  uv run --extra analysis python scripts/followup/screen_score.py --data <InsectDetection/data> --turin <grouped_plit_subset>
Primary: mean absolute count error per image on the 230 March-2024 scans, original labels, v2's thresholds for every recipe, mean of 3 seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from rescore import FOLLOWUP, GRID, OUT, abs_err, at, corrected, ground_truth, n_pred, n_true
from turin_test import CLASSES, REPO, capture_day, day_bootstrap, images, measures, per_image, truth
from ppv2.metrics import Det, ap_per_class, map_summary, operating_point  # on the path through rescore

RUNS = FOLLOWUP / "screen"
RECIPES, SEEDS = ("v2", "turns", "turns_turin"), (42, 43, 44)
THR = {0: 0.60, 1: 0.55}
CONTRASTS = (("turns", "v2"), ("turns_turin", "v2"), ("turns_turin", "turns"))
SHARED_DAYS = {"260115", "260223"}
N_BOOT, DENSE, MAX_SPECIES_LOSS = 10_000, 20, 1.05


def load(recipe: str, seed: int, name: str) -> dict[str, list[Det]]:
    d = json.loads((RUNS / f"{recipe}_s{seed}" / f"predictions_{name}.json").read_text())
    return {k: [Det(int(c), s, tuple(b)) for c, s, *b in v] for k, v in d.items()}


def qualifies(mae: Mapping[str, np.ndarray], false: Mapping[str, np.ndarray], recipe: str) -> dict[str, bool]:
    """mae and false: recipe -> (seed, species). All four must hold for a recipe to go to cross-validation."""
    new, old = mae[recipe], mae["v2"]
    return {"lower mean count error than v2": bool(new.mean() < old.mean()),
            "every seed below the v2 mean": bool((new.mean(1) < old.mean()).all()),
            "neither species more than 5% worse": bool((new.mean(0) <= MAX_SPECIES_LOSS * old.mean(0)).all()),
            "false detections on empty traps within the range of v2": bool((false[recipe].mean(0) <= false["v2"].max(0)).all())}


def choose(mae: Mapping[str, np.ndarray], false: Mapping[str, np.ndarray]) -> str | None:
    ok = [r for r in mae if r != "v2" and all(qualifies(mae, false, r).values())]
    return min(ok, key=lambda r: mae[r].mean()) if ok else None


def rel_change(a: np.ndarray, b: np.ndarray, groups: Sequence[str], seed: int = 42) -> list[float]:
    """Relative change of the macro count error, a against b, (seed, image, species). 95% interval from resampling capture groups (all images of a
    group together) and, independently for each recipe, its seeds. Three seeds are few, so the seed part is rough."""
    rng, idx = np.random.default_rng(seed), [np.flatnonzero(np.array(groups) == g) for g in sorted(set(groups))]
    x, y, draws = a.mean(2), b.mean(2), []
    for _ in range(N_BOOT):
        i = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        draws.append(x[rng.integers(0, len(x), len(x))][:, i].mean() / y[rng.integers(0, len(y), len(y))][:, i].mean() - 1)
    return [round(float(v), 3) for v in (a.mean() / b.mean() - 1, *np.percentile(draws, [2.5, 97.5]))]


def spread(v: Sequence[float]) -> dict[str, object]:
    return {"mean": round(float(np.mean(v)), 3), "seeds": [round(float(x), 3) for x in v]}


def march(args) -> tuple[dict, str | None]:
    rows = {r["image"]: r for r in csv.DictReader(open(REPO / "configs/folds.csv"))}
    names = sorted(n for n, r in rows.items() if r["holdout"] == "test")
    groups, gt = [rows[n]["group"] for n in names], ground_truth(args.data)
    review = json.loads((FOLLOWUP / "label_review.json").read_text())
    preds = {(r, s): load(r, s, "march2024") for r in RECIPES for s in SEEDS}
    if any(set(p) != set(names) for p in preds.values()):
        raise ValueError("a run does not cover the 230 hold-out images")
    counts, k, out, chosen = {q: n_pred(p, names) for q, p in preds.items()}, at([THR[c] for c in CLASSES]), {}, None
    for tag, g in (("original labels", gt), ("corrected labels, undecided left out", corrected(gt, review, "keep"))):
        true, sub = n_true(g, names), {n: g[n] for n in names}
        err = {r: np.stack([abs_err(counts[r, s], true, k) for s in SEEDS]) for r in RECIPES}
        empty, sparse = true.sum(1) == 0, true[:, 1] <= DENSE
        mae, false = {r: e.mean(1) for r, e in err.items()}, {r: e[:, empty].mean(1) for r, e in err.items()}
        block = out[tag] = {"recipes": {}, "relative change of the macro count error": {f"{a} vs {b}": rel_change(err[a], err[b], groups) for a, b in CONTRASTS},
                            "selection rule": {r: qualifies(mae, false, r) for r in RECIPES[1:]}, "goes to cross-validation": choose(mae, false)}
        for r in RECIPES:
            op = {c: [operating_point(sub, preds[r, s], c, THR[c]) for s in SEEDS] for c in CLASSES}
            ap = [map_summary(ap_per_class(sub, preds[r, s], list(CLASSES)), CLASSES) for s in SEEDS]
            grid = np.stack([np.abs(counts[r, s] - true[:, :, None]).mean(0) for s in SEEDS]).mean(0)
            block["recipes"][r] = {"MAE macro": spread(mae[r].mean(1)), **{f"MAE {n}": spread(mae[r][:, c]) for c, n in CLASSES.items()},
                                   f"MAE OI, traps with at most {DENSE} OI": spread(err[r][:, sparse, 1].mean(1)),
                                   **{f"bias {n}": spread([o["count_bias"] for o in op[c]]) for c, n in CLASSES.items()},
                                   **{f"F1 {n}": spread([o["F1"] for o in op[c]]) for c, n in CLASSES.items()},
                                   **{f"false {n} per empty trap": spread(false[r][:, c]) for c, n in CLASSES.items()}, "mAP50": spread([a["mAP50"] for a in ap]),
                                   "best possible thresholds, chosen on these images (optimistic)": {"ST, OI": GRID[grid.argmin(1)].tolist(), "MAE macro": round(float(grid.min(1).mean()), 3)}}
        chosen = block["goes to cross-validation"] if tag == "original labels" else chosen
    return out, chosen


def turin(data: Path) -> dict:
    gt, out = {p.name: truth(p, "test") for p in images(data, "test")}, {}
    for part, keep in (("all 185", set(gt)), ("without the 2 shared days", {n for n in gt if capture_day(n) not in SHARED_DAYS})):
        sub = {n: v for n, v in gt.items() if n in keep}
        days = [capture_day(n) for n in sub]
        for scale in ("native", "shipped"):
            block = out[f"{part}, {scale} size"] = {"images": len(sub), "capture days": len(set(days)), "recipes": {}}
            table = {}
            for r in RECIPES:
                preds = [load(r, s, f"turin_{scale}") for s in SEEDS]
                a = [per_image(sub, p, THR) for p in preds]
                m, ap = [measures(x) for x in a], [map_summary(ap_per_class(sub, {n: p[n] for n in sub}, list(CLASSES)), CLASSES)["mAP50"] for p in preds]
                table[r] = np.stack(a)
                block["recipes"][r] = {**{k: spread([x[k] for x in m]) for k in m[0]}, "mAP50": spread(ap)}
            for new, old in CONTRASTS:
                def change(i, new=new, old=old):
                    x, y = ([measures(t[i]) for t in table[q]] for q in (new, old))
                    return {k: float(np.mean([v[k] for v in x]) - np.mean([v[k] for v in y])) for k in ("MAE macro", "F1 ST", "F1 OI")}
                ci = day_bootstrap(change, days)
                block[f"{new} minus {old}"] = {k: [round(v, 3), *ci[k]] for k, v in change(np.arange(len(sub))).items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--turin", type=Path, required=True)
    args = ap.parse_args()
    res, chosen = march(args)
    out = {"March-2024 hold-out": res, "Turin reserved part": turin(args.turin), "goes to cross-validation": chosen}
    (OUT / "screen_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
