"""Figure 2 of the expanded paper: the released model on images of Dho et al. (2026), open part only, and what happened to the labelled insects.

  uv run --extra analysis python scripts/paper_figure2.py --turin <grouped_plit_subset> --out paper/figures/fig2.pdf
Images (CC BY 4.0) are chosen by rule, not by eye: (a) the open-part image with the most insects found, (b) the one with the most ST seen below the
threshold, among images with 3 to 12 labelled insects; ties go to the first name. Fates as in scripts/followup/turin_errors.py; the reserved part is not read.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/followup"))
from turin_errors import SPLITS, fate, iou, matched  # noqa: E402
from turin_test import CLASSES, TURIN, images, truth  # noqa: E402

COLORS = {0: "#257de0", 1: "#f47230"}  # as in paper_figure.py: ST, OI
INK, INK2 = "#191919", "#666666"
HALO = [pe.withStroke(linewidth=2.4, foreground=INK)]
FATES = ("found", "detected, box overlaps less than 0.5 or shared", "found as the other species", "seen, below the threshold",
         "other species, weak or badly placed", "not seen at all")
SHORT = {"found": "found", "detected, box overlaps less than 0.5 or shared": "detected, box mismatch", "found as the other species": "other species",
         "seen, below the threshold": "below threshold", "other species, weak or badly placed": "other species, weak", "not seen at all": "not seen"}
GREYS = ("#191919", "#4d4d4d", "#808080", "#a6a6a6", "#c8c8c8", "#e3e3e3")  # one ink, light to dark by fate order: no hue carries meaning


def image_fates(gt, raw, thr) -> list[tuple[object, str]]:
    kept = [p for p in raw if p[1] >= thr[p[0]]]
    out = []
    for c in CLASSES:
        g, p = [d for d in gt if d.cls == c], [q for q in kept if q[0] == c]
        hits = {i for i, _ in matched(g, p, 0.5)}
        out += [(d, fate(d, kept, raw, i in hits)) for i, d in enumerate(g)]
    return out


def choose(rows: list[tuple[str, Path, list]]) -> tuple[tuple, tuple]:
    ok = [r for r in rows if 3 <= len(r[2]) <= 12]
    best = lambda what, cls: max(ok, key=lambda r: (sum(f == what and d.cls in cls for d, f in r[2]), -ok.index(r)))  # noqa: E731
    return best("found", (0, 1)), best("seen, below the threshold", (0,))


def panel_image(ax, path: Path, fates, raw, thr) -> None:
    ax.imshow(np.asarray(Image.open(path).convert("RGB")))
    for d, f in fates:
        x1, y1, x2, y2 = d.box
        ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.0, ec="white", ls=(0, (3, 2))))
    for c, s, *b in raw:
        if s >= thr[c]:
            ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=1.4, ec=COLORS[c], path_effects=HALO))
            ax.text(b[0], b[1] - 4, f"{CLASSES[c]} {s:.2f}", color="white", fontsize=6, va="bottom", clip_on=True,
                    bbox=dict(boxstyle="square,pad=0.12", fc=COLORS[c], ec="none"))
        elif any(iou(d.box, b) >= 0.1 and d.cls == c for d, f in fates if f == "seen, below the threshold"):
            ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=1.0, ec=COLORS[c], ls=(0, (1, 1.5))))
            ax.text(b[0], b[3] + 4, f"{s:.2f}" if s >= 0.005 else "<0.01", color=INK, fontsize=6, va="top", clip_on=True,
                    path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#c2c2c2")


def panel_fates(ax, counts: dict[str, Counter]) -> None:
    names = list(CLASSES.values())
    for k, n in enumerate(names):
        total, left = sum(counts[n].values()), 0.0
        for f, grey in zip(FATES, GREYS):
            w = 100 * counts[n][f] / total
            ax.barh(k, w, left=left, color=grey, height=0.55, ec="white", lw=1.0)
            if w >= 6:
                ax.text(left + w / 2, k, f"{w:.0f}", ha="center", va="center", fontsize=6, color="white" if grey in GREYS[:3] else INK)
            left += w
    ax.set_yticks(range(len(names)), [f"{n}\n(n = {sum(counts[n].values())})" for n in names], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Labelled insects, % (open part)", fontsize=7, color=INK)
    ax.tick_params(axis="x", labelsize=7, colors=INK2)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    handles = [mpatches.Patch(color=g, label=SHORT[f]) for f, g in zip(FATES, GREYS)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=3, frameon=False, fontsize=6.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run = json.loads((TURIN / "predictions_shipped.json").read_text())
    thr = {int(c): t for c, t in run["thresholds"].items()}
    rows, counts = [], {n: Counter() for n in CLASSES.values()}
    for split in SPLITS:
        for p in images(args.turin, split):
            fates = image_fates(truth(p, split), run["predictions"][f"{split}/{p.name}"], thr)
            rows.append((f"{split}/{p.name}", p, fates))
            for d, f in fates:
                counts[CLASSES[d.cls]][f] += 1
    picks = choose(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.0, 4.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.40], hspace=0.30, wspace=0.06)
    for k, (key, path, fates) in enumerate(picks):
        ax = fig.add_subplot(gs[0, k])
        panel_image(ax, path, fates, run["predictions"][key], thr)
        ax.text(0.0, 1.02, "ab"[k], transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
    ax = fig.add_subplot(gs[1, :])
    panel_fates(ax, counts)
    ax.text(-0.08, 1.05, "c", transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=300)
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    print(f"wrote {args.out}; images: {[k for k, _, _ in picks]}; fates: { {n: dict(c) for n, c in counts.items()} }")


if __name__ == "__main__":
    main()
