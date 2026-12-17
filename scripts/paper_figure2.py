"""Figure 2 of the expanded paper: relative change in mean count error for every change tested against PEST PATROL v2.

  uv run --extra analysis python scripts/paper_figure2.py --out paper/figures/fig2.pdf
Same numbers as tables/alternatives.md (paper_numbers.alternatives), without the 2024 recipe, which is the baseline v2 replaced, not a change to it.
Filled markers: grouped cross-validation; open markers: hold-out. One ink, so the evaluation is told by shape and by the label.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paper_numbers import ROOT, alternatives  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"  # as in paper_figure.py


def draw(rows: list[dict]) -> plt.Figure:
    rows = [r for r in rows if not r["change"].startswith("2024 recipe")]
    fig, ax = plt.subplots(figsize=(7.0, 0.42 * len(rows) + 1.0))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        m, lo, hi = (100 * x for x in r["rel"])
        cv = r["evaluation"].startswith("grouped")
        ax.plot([lo, hi], [y, y], color=INK, lw=1.6, solid_capstyle="round")
        ax.plot(m, y, marker="o", ms=8, mfc=INK if cv else "white", mec=INK, mew=1.6, ls="none", zorder=3)
        ax.text(hi + 2, y, f"{m:+.1f}%", va="center", fontsize=7, color=INK2)
    labels = [f"{r['change'].replace(' (reference: flips and quarter-turns)', ' to flips and quarter-turns')}\n"
              f"{r['evaluation']}, {r['seeds']} seed{'s' if r['seeds'] > 1 else ''}" for r in rows]
    ax.set_yticks(ys, labels, fontsize=7, color=INK)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Relative change in mean count error per trap, % (95% CI)", fontsize=7, color=INK)
    ax.tick_params(axis="x", labelsize=7, colors=INK2)
    ax.tick_params(axis="y", length=0)
    lo_all = min(100 * r["rel"][1] for r in rows)
    ax.text(lo_all, len(rows) - 0.35, "lower error than the reference", fontsize=7, color=INK2, va="bottom")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.set_ylim(-0.6, len(rows) - 0.1)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--followup", type=Path, default=ROOT / "results/summary/followup")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = draw(alternatives(args.followup))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=300)
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
