"""Grouped, source-stratified CV folds and the temporal hold-out split."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from sklearn.model_selection import StratifiedGroupKFold

from .dataset import Item
from .groups import connected_groups, smarttrap_week

HOLDOUT_TEST_SOURCE = "scan_2024"


def assign_groups(items: Sequence[Item], dup_pairs: Sequence[tuple[str, str, int]], min_inliers: int) -> dict[str, str]:
    """Same-trap groups: geometric duplicates (>= min_inliers) for all sources except the smart trap,
    whose time-lapse frames of one fixed scene are grouped by ISO week instead."""
    src = {it.name: it.source for it in items}
    linked = [(a, b) for a, b, n in dup_pairs
              if n >= min_inliers and src[a] != "smarttrap" and src[b] != "smarttrap"]
    groups = connected_groups((it.name for it in items), linked)
    return {n: smarttrap_week(n) if src[n] == "smarttrap" else g for n, g in groups.items()}


def kfold_assignment(items: Sequence[Item], groups: dict[str, str], n_folds: int, seed: int) -> dict[str, int]:
    """Fold index (1..n_folds) per image; groups never split, folds balanced by source."""
    names = [it.name for it in items]
    y = [it.source for it in items]
    g = [groups[n] for n in names]
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = {}
    for k, (_, test_idx) in enumerate(skf.split(names, y, g), start=1):
        fold.update({names[i]: k for i in test_idx})
    return fold


def holdout_role(item: Item) -> str:
    return "test" if item.source == HOLDOUT_TEST_SOURCE else "train"


def check_no_group_crosses(items: Sequence[Item], groups: dict[str, str], key: dict[str, object], what: str) -> None:
    by_group: dict[str, set] = {}
    for it in items:
        by_group.setdefault(groups[it.name], set()).add(key[it.name])
    bad = {g: v for g, v in by_group.items() if len(v) > 1}
    if bad:
        raise ValueError(f"groups split across {what}: {list(bad.items())[:5]}")


def fold_summary(items: Sequence[Item], fold: dict[str, int]) -> list[dict]:
    rows = []
    for k in sorted(set(fold.values())):
        its = [it for it in items if fold[it.name] == k]
        cls = Counter(l.cls for it in its for l in it.labels)
        rows.append(dict(fold=k, images=len(its), ST=cls[0], OI=cls[1],
                         background=sum(1 for it in its if not it.labels),
                         **{f"src_{s}": c for s, c in sorted(Counter(it.source for it in its).items())}))
    return rows
