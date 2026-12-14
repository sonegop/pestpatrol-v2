"""Write folds.csv: same-trap groups, 10 grouped source-stratified CV folds, temporal hold-out role.

  python scripts/make_folds.py --data <dir with images/ labels/> \
      --pairs outputs/duplicate_candidates.csv --out configs/folds.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.dataset import read_items  # noqa: E402
from ppv2.folds import (assign_groups, check_no_group_crosses, fold_summary,  # noqa: E402
                        holdout_role, kfold_assignment)

N_FOLDS, SEED, MIN_INLIERS = 10, 42, 150
EXPECTED = dict(images=615, ST=1329, OI=1506, background=150)  # Checola et al. 2024, Table 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    items = read_items(args.data / "images", args.data / "labels")
    cls = Counter(l.cls for it in items for l in it.labels)
    got = dict(images=len(items), ST=cls[0], OI=cls[1], background=sum(1 for it in items if not it.labels))
    if got != EXPECTED:
        raise ValueError(f"dataset does not match the paper's Table 1: {got} != {EXPECTED}")

    pairs = [(r["a"], r["b"], int(r["inliers"])) for r in csv.DictReader(open(args.pairs))]
    groups = assign_groups(items, pairs, MIN_INLIERS)
    fold = kfold_assignment(items, groups, N_FOLDS, SEED)
    role = {it.name: holdout_role(it) for it in items}
    check_no_group_crosses(items, groups, fold, "CV folds")
    check_no_group_crosses(items, groups, role, "hold-out train/test")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "source", "group", "n_ST", "n_OI", "fold", "holdout"])
        for it in items:
            c = Counter(l.cls for l in it.labels)
            w.writerow([it.name, it.source, groups[it.name], c[0], c[1], fold[it.name], role[it.name]])

    multi = Counter(groups.values())
    print(f"{len(items)} images, {len(multi)} groups; multi-image groups: "
          f"{sum(1 for v in multi.values() if v > 1)} covering {sum(v for v in multi.values() if v > 1)} images")
    for r in fold_summary(items, fold):
        print(r)
    print("hold-out:", Counter(role.values()))


if __name__ == "__main__":
    main()
