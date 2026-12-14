"""Figure 1 of the PEST PATROL v2 preprint, from stored outputs only.

(a) A March-2024 hold-out scan with the tile grid and the detections of the model trained without
    that scan (stored hold-out predictions, per-class operating thresholds), plus two zoomed crops.
(b) mAP50-95 per cross-validation test fold: the 2024 recipe vs PEST PATROL v2 (paired folds), with the
    Nadeau-Bengio corrected interval from paper_sensitivity.py.

  python scripts/paper_figure.py --data <InsectDetection/data> --image 20240318_143822_0080.jpg \
      --pred outputs/runs/D_26s_tile3072/holdout/predictions.json \
      --summary outputs/summary/summary.json \
      --sensitivity outputs/summary/sensitivity.json --out paper/figures/fig1.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.tiling import TileSpec, scale_factor, windows  # noqa: E402

REF, NEW = "A_v8s_full1280", "D_26s_tile3072"
COLORS = {0: "#257de0", 1: "#f47230"}  # categorical slots 1-2 (validated); ST, OI
NAMES = {0: "ST", 1: "OI"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
HALO = [pe.withStroke(linewidth=2.6, foreground=INK)]


def draw_box(ax, box, cls, conf, lw=1.4, label=True, fs=7):
    x1, y1, x2, y2 = box
    r = mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=lw, ec=COLORS[cls], path_effects=HALO)
    ax.add_patch(r)
    if label:
        ax.text(x1, y1 - 6, f"{NAMES[cls]} {conf:.2f}", color="white", fontsize=fs, va="bottom", clip_on=True,
                bbox=dict(boxstyle="square,pad=0.15", fc=COLORS[cls], ec="none"))


def zoom_window(box, w, h, k=3.0):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = k * max(box[2] - box[0], box[3] - box[1])
    return int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, w)), int(min(cy + half, h))


def zoom_windows(dets, w, h, n=2):
    """Up to n crops, highest confidence first, each covering detections not shown by an earlier one."""
    out = []
    for d in sorted(dets, key=lambda d: -d[1]):
        cx, cy = (d[2] + d[4]) / 2, (d[3] + d[5]) / 2
        if not any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in out):
            out.append(zoom_window(d[2:], w, h))
        if len(out) == n:
            break
    return out


def panel_zoom(ax, rgb, dets, win):
    x0, y0, x1, y1 = win
    ax.imshow(rgb[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    for d in dets:
        if x0 <= (d[2] + d[4]) / 2 <= x1 and y0 <= (d[3] + d[5]) / 2 <= y1:
            draw_box(ax, d[2:], d[0], d[1], lw=1.6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(INK)


def panel_scan(ax, zoom_axes, rgb, dets, spec):
    h, w = rgb.shape[:2]
    ax.imshow(rgb)
    s = scale_factor(w, h, spec.long_side)
    W, H = round(w * s), round(h * s)
    for v in windows(W, H, spec.tile, spec.overlap):
        ax.add_patch(mpatches.Rectangle((v.x0 / s, v.y0 / s), (v.x1 - v.x0) / s, (v.y1 - v.y0) / s,
                                        fill=False, lw=0.7, ls=(0, (4, 3)), ec=INK, alpha=0.75))
    for c, conf, *box in dets:
        draw_box(ax, box, c, conf, lw=1.2, label=False)
    ax.set_axis_off()
    for i, (axz, win) in enumerate(zip(zoom_axes, zoom_windows(dets, w, h, len(zoom_axes))), start=1):
        panel_zoom(axz, rgb, dets, win)
        x0, y0, x1, y1 = win
        ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.0, ec="white", path_effects=HALO))
        ax.text(x1 + 25, y0, str(i), color="white", fontsize=7, fontweight="bold", va="top", path_effects=HALO)
        axz.text(0.03, 0.97, str(i), transform=axz.transAxes, color="white", fontsize=7, fontweight="bold",
                 va="top", path_effects=HALO)
    handles = [mpatches.Patch(fc="none", ec=COLORS[k], lw=1.6, label=f"{n}") for k, n in NAMES.items()]
    handles.append(mpatches.Patch(fc="none", ec=INK, lw=0.8, ls="--", label=f"{spec.tile} px tile"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.10), ncol=3, frameon=False, fontsize=7,
              handlelength=1.2, columnspacing=1.0)


def panel_folds(ax, s, corr):
    folds = sorted({k.split("|")[1] for k in s["cv"] if k.startswith(f"{NEW}|")}, key=lambda f: int(f[1:]))
    a = np.array([s["cv"][f"{REF}|{f}"]["mAP50_95"] for f in folds])
    d = np.array([s["cv"][f"{NEW}|{f}"]["mAP50_95"] for f in folds])
    for ya, yd in zip(a, d):
        ax.plot([0, 1], [ya, yd], color=INK2, lw=0.9, alpha=0.7, marker="o", ms=3.5, mec="white", mew=0.6)
    ax.plot([0, 1], [a.mean(), d.mean()], color=INK, lw=2.0, marker="o", ms=6, mec="white", mew=0.8)
    m, lo, hi = corr[f"{NEW} - {REF}"]["mAP50_95"]
    ax.text(1.06, d.mean(), f"mean of {len(folds)} folds\nΔ {m:+.3f}\napprox. 95% CI\n[{lo:+.3f}, {hi:+.3f}]",
            va="center", fontsize=7, color=INK)
    ax.text(1.06, d.max(), f"improved in {int((d > a).sum())}/{len(folds)} folds", va="bottom", fontsize=7, color=INK2)
    ax.set_xlim(-0.25, 1.75)
    ax.set_xticks([0, 1], ["2024 recipe\nYOLOv8s, 1280 px", "PEST PATROL v2\nYOLO26s, tiles"], fontsize=7)
    ax.set_title("mAP50-95 on each test fold", loc="left", fontsize=8, color=INK2, pad=8)
    ax.tick_params(axis="y", labelsize=7, colors=INK2)
    ax.tick_params(axis="x", colors=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c2c2c2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--sensitivity", type=Path, required=True, help="outputs/summary/sensitivity.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    s = json.loads(args.summary.read_text())
    thr = {int(k): float(v) for k, v in s["thresholds"][NEW].items()}
    bgr = cv2.imread(str(args.data / "images" / args.image))
    if bgr is None:
        raise FileNotFoundError(args.image)
    dets = [d for d in json.loads(args.pred.read_text())[args.image] if d[1] >= thr[int(d[0])]]

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.0, 4.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.8, 1.55], height_ratios=[1, 1], wspace=0.30, hspace=0.12)
    ax_scan = fig.add_subplot(gs[:, 0])
    zoom_axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    ax_folds = fig.add_subplot(gs[:, 2])
    panel_scan(ax_scan, zoom_axes, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dets, TileSpec())
    panel_folds(ax_folds, s, json.loads(args.sensitivity.read_text())["corrected_paired"])
    for ax, letter, dx in ((ax_scan, "a", -0.02), (ax_folds, "b", -0.12)):
        ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=300)
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    print(f"wrote {args.out} ({len(dets)} detections on {args.image})")


if __name__ == "__main__":
    main()
