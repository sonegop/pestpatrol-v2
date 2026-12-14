"""Numbers and tables for the PEST PATROL v2 preprint, generated from the analysis outputs.

Every figure quoted in the manuscript comes from here: `paper/_variables.yml` (Quarto
`{{< var key >}}` shortcodes) and markdown tables in `paper/tables/`.

  python scripts/paper_numbers.py --summary outputs/summary/summary.json \
      --check outputs/handover/pestpatrol_v2/check_all.json \
      --production outputs/production/D_26s_tile3072/all/manifest.json \
      --holdout-run outputs/runs/D_26s_tile3072/holdout/manifest.json --data <InsectDetection/data> \
      --sensitivity outputs/summary/sensitivity.json --out paper
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REF, NEW, BIG, KD, B26, DEPLOYED = ("A_v8s_full1280", "D_26s_tile3072", "E_26l_tile3072",
                                    "G_26s_tile3072_kdE", "B_26s_full1280", "Z_deployed_v8m640")
LABELS = {REF: "YOLOv8s, whole image 1280 px (2024 recipe)", B26: "YOLO26s, whole image 1280 px",
          NEW: "YOLO26s, tiles (PEST PATROL v2)", BIG: "YOLO26l, tiles",
          KD: "YOLO26s, tiles, distilled from YOLO26l", DEPLOYED: "YOLOv8m, 640 px (previous model, local PEST PATROL tools, threshold 0.25)"}


def sep(*widths: int) -> str:
    """Pipe-table separator; dash counts set relative column widths when the table wraps."""
    return "|" + "|".join("-" * w for w in widths) + "|"


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def ci(t) -> str:
    m, lo, hi = t
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def ci_txt(t) -> str:
    m, lo, hi = t
    return f"{m:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})"


def insect_px(data: Path, folds: Path, long_sides=(1280, 3072)) -> dict:
    """Median insect size (box long side, px) per image type after resizing the image to each long side."""
    from PIL import Image

    rows = list(csv.DictReader(open(folds)))
    kinds = {"scan": ("scan_2023", "scan_2024"), "photo": ("lab_IMG", "lab_PXL", "field")}
    out = {}
    for kind, srcs in kinds.items():
        sizes: dict[int, list[float]] = {L: [] for L in long_sides}
        for r in (r for r in rows if r["source"] in srcs):
            w, h = Image.open(data / "images" / r["image"]).size
            lab = data / "labels" / (Path(r["image"]).stem + ".txt")
            for line in lab.read_text().split("\n") if lab.exists() else []:
                if line.strip():
                    _, _, _, bw, bh = map(float, line.split()[:5])
                    for L in long_sides:
                        sizes[L].append(max(bw * w, bh * h) * L / max(w, h))
        for L in long_sides:
            out[f"px_{kind}_{L}"] = int(round(float(np.median(sizes[L]))))
    return out


def cv_stats(s: dict, cand: str) -> dict:
    keys = [k for k in s["cv"] if k.startswith(f"{cand}|")]
    out: dict[str, Any] = {"folds": len(keys)}
    for m in ("mAP50", "mAP50_95", "AP50_ST", "AP50_OI"):
        v = np.array([s["cv"][k][m] for k in keys])
        out[m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"))
    return out


def dataset_facts(folds: Path) -> dict:
    rows = list(csv.DictReader(open(folds)))
    groups = Counter(r["group"] for r in rows)
    src = {r["group"]: r["source"] for r in rows}
    dup = [g for g, n in groups.items() if n > 1 and src[g] != "smarttrap"]
    hold = [r for r in rows if r["holdout"] == "test"]
    return dict(
        n_images=len(rows), n_st=sum(int(r["n_ST"]) for r in rows), n_oi=sum(int(r["n_OI"]) for r in rows),
        n_empty=sum(1 for r in rows if int(r["n_ST"]) + int(r["n_OI"]) == 0),
        n_dup_groups=len(dup), n_dup_images=sum(groups[g] for g in dup),
        n_holdout=len(hold), n_holdout_train=len(rows) - len(hold),
        holdout_st=sum(int(r["n_ST"]) for r in hold), holdout_oi=sum(int(r["n_OI"]) for r in hold),
        holdout_empty=sum(1 for r in hold if int(r["n_ST"]) + int(r["n_OI"]) == 0),
        sources=dict(Counter(r["source"] for r in rows)),
    )


def table_cv(s: dict) -> str:
    lines = ["| Model | Folds | mAP50 | mAP50-95 | AP50 ST | AP50 OI |", sep(24, 6, 20, 20, 20, 20)]
    for c in (REF, B26, NEW, BIG, KD):
        st = cv_stats(s, c)
        cells = [f"{f3(st[m][0])} ± {f3(st[m][1])}" for m in ("mAP50", "mAP50_95", "AP50_ST", "AP50_OI")]
        name = f"**{LABELS[c]}**" if c == NEW else LABELS[c]
        lines.append(f"| {name} | {st['folds']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def table_paired(corr: dict) -> str:
    lines = ["| Comparison | Folds | Δ mAP50 | Δ mAP50-95 |", sep(34, 7, 28, 28)]
    rows = ((NEW, REF, "v2 vs 2024 recipe"), (NEW, B26, "tiles vs whole image, YOLO26s"),
            (B26, REF, "YOLO26s vs YOLOv8s, whole image"), (BIG, NEW, "YOLO26l vs YOLO26s, tiles"),
            (KD, NEW, "distilled vs plain YOLO26s, tiles"))
    for a, b, what in rows:
        c = corr[f"{a} - {b}"]
        lines.append(f"| {what} | {len(c['folds'])} | {ci(c['mAP50'])} | {ci(c['mAP50_95'])} |")
    return "\n".join(lines) + "\n"


def table_holdout(s: dict) -> str:
    lines = ["| Model | mAP50 | mAP50-95 | F1 ST / OI | Count error ST / OI | False detections per empty trap ST / OI |",
             sep(26, 8, 11, 16, 14, 18)]
    for c in (DEPLOYED, REF, NEW):
        h = s["holdout"][c]
        name = f"**{LABELS[c]}**" if c == NEW else LABELS[c]
        lines.append(f"| {name} | {f3(h['mAP50'])} | {f3(h['mAP50_95'])} | {f3(h['ST_F1'])} / {f3(h['OI_F1'])} | "
                     f"{f2(h['ST_count_MAE'])} / {f2(h['OI_count_MAE'])} | "
                     f"{f2(h['ST_FP_per_empty_image'])} / {f2(h['OI_FP_per_empty_image'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--check", type=Path, required=True)
    ap.add_argument("--production", type=Path, required=True)
    ap.add_argument("--holdout-run", type=Path, required=True)
    ap.add_argument("--folds", type=Path, default=ROOT / "configs" / "folds.csv")
    ap.add_argument("--data", type=Path, required=True, help="dataset dir with images/ and labels/")
    ap.add_argument("--sensitivity", type=Path, required=True, help="outputs/summary/sensitivity.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    s = json.loads(args.summary.read_text())
    chk = json.loads(args.check.read_text())
    prod = json.loads(args.production.read_text())
    hrun = json.loads(args.holdout_run.read_text())
    sens = json.loads(args.sensitivity.read_text())
    corr, t23 = sens["corrected_paired"], sens["thresholds_2023_images"][NEW]
    d = dataset_facts(args.folds)
    if (d["n_images"], d["n_st"], d["n_oi"]) != (615, 1329, 1506):
        raise ValueError(f"dataset counts differ from Checola et al. 2024 Table 1: {d}")
    new, ref = cv_stats(s, NEW), cv_stats(s, REF)
    oof, th = s["oof"][NEW], s["thresholds"][NEW]
    hn, hr, hz = s["holdout"][NEW], s["holdout"][REF], s["holdout"][DEPLOYED]
    p = s["paired"]
    spec = prod["spec"]
    v = {
        **{k: val for k, val in d.items() if k != "sources"},
        **{f"src_{k}": n for k, n in d["sources"].items()},
        "cv_folds": new["folds"],
        "new_map50": f3(new["mAP50"][0]), "new_map50_sd": f3(new["mAP50"][1]),
        "new_map": f3(new["mAP50_95"][0]), "new_map_sd": f3(new["mAP50_95"][1]),
        "ref_map50": f3(ref["mAP50"][0]), "ref_map50_sd": f3(ref["mAP50"][1]),
        "ref_map": f3(ref["mAP50_95"][0]), "ref_map_sd": f3(ref["mAP50_95"][1]),
        "d_map50": ci(p[f"{NEW} - {REF}"]["mAP50"]), "d_map": ci(p[f"{NEW} - {REF}"]["mAP50_95"]),
        "d_map_abs": "{:.3f} (approximate 95% CI {:.3f} to {:.3f})".format(*corr[f"{NEW} - {REF}"]["mAP50_95"]),
        "dc_map_txt": ci_txt(corr[f"{NEW} - {REF}"]["mAP50_95"]),
        "dc_tile_txt": ci_txt(corr[f"{NEW} - {B26}"]["mAP50_95"]),
        "dc_b26_txt": ci_txt(corr[f"{B26} - {REF}"]["mAP50_95"]),
        "dc_big_txt": ci_txt(corr[f"{BIG} - {NEW}"]["mAP50_95"]), "dc_kd_txt": ci_txt(corr[f"{KD} - {NEW}"]["mAP50_95"]),
        "tile_folds_positive": sum(x > 0 for x in corr[f"{NEW} - {B26}"]["mAP50_95_per_fold"]),
        "tile_folds": len(corr[f"{NEW} - {B26}"]["folds"]),
        "ratio_test_train": f"{corr[f'{NEW} - {REF}']['test_train_ratio']:.2f}",
        "ref_thr_st": f2(s["thresholds"][REF]["0"]), "ref_thr_oi": f2(s["thresholds"][REF]["1"]),
        "t23_thr_st": f2(t23["thresholds"]["0"]), "t23_thr_oi": f2(t23["thresholds"]["1"]),
        "t23_f1_oi": f3(t23["holdout"]["OI_F1"]), "t23_mae_oi": f2(t23["holdout"]["OI_count_MAE"]),
        "t23_f1_st": f3(t23["holdout"]["ST_F1"]), "t23_mae_st": f2(t23["holdout"]["ST_count_MAE"]),
        "t23_fp_st": f2(t23["holdout"]["ST_FP_per_empty_image"]), "t23_fp_oi": f2(t23["holdout"]["OI_FP_per_empty_image"]),
        "ho_ref_fp_oi": f2(hr["OI_FP_per_empty_image"]),
        "d_map_txt": ci_txt(p[f"{NEW} - {REF}"]["mAP50_95"]), "d_map50_txt": ci_txt(p[f"{NEW} - {REF}"]["mAP50"]),
        "d_big_txt": ci_txt(p[f"{BIG} - {NEW}"]["mAP50_95"]), "d_kd_txt": ci_txt(p[f"{KD} - {NEW}"]["mAP50_95"]),
        "d_b26_txt": ci_txt(p[f"{B26} - {REF}"]["mAP50_95"]),
        "new_better_folds": sum(s["cv"][f"{NEW}|{f}"]["mAP50_95"] > s["cv"][f"{REF}|{f}"]["mAP50_95"]
                                for f in p[f"{NEW} - {REF}"]["folds"]),
        "d_big": ci(p[f"{BIG} - {NEW}"]["mAP50_95"]), "d_kd": ci(p[f"{KD} - {NEW}"]["mAP50_95"]),
        "d_b26": ci(p[f"{B26} - {REF}"]["mAP50_95"]), "b26_folds": len(p[f"{B26} - {REF}"]["folds"]),
        "thr_st": f2(th["0"]), "thr_oi": f2(th["1"]),
        "oof_f1_st": f3(oof["ST_F1"]), "oof_f1_oi": f3(oof["OI_F1"]),
        "oof_mae_st": f2(oof["ST_count_MAE"]), "oof_mae_oi": f2(oof["OI_count_MAE"]),
        "oof_fp_st": f2(oof["ST_FP_per_empty_image"]), "oof_fp_oi": f2(oof["OI_FP_per_empty_image"]),
        "ho_new_map": f3(hn["mAP50_95"]), "ho_ref_map": f3(hr["mAP50_95"]), "ho_old_map": f3(hz["mAP50_95"]),
        "ho_new_f1_st": f3(hn["ST_F1"]), "ho_new_f1_oi": f3(hn["OI_F1"]),
        "ho_new_fp_st": f2(hn["ST_FP_per_empty_image"]), "ho_new_fp_oi": f2(hn["OI_FP_per_empty_image"]),
        "ho_old_fp_st": f2(hz["ST_FP_per_empty_image"]), "ho_old_fp_oi": f2(hz["OI_FP_per_empty_image"]),
        "ho_new_map50": f3(hn["mAP50"]), "ho_ref_map50": f3(hr["mAP50"]), "ho_old_map50": f3(hz["mAP50"]),
        "ho_new_mae_st": f2(hn["ST_count_MAE"]), "ho_new_mae_oi": f2(hn["OI_count_MAE"]),
        "ho_old_mae_st": f2(hz["ST_count_MAE"]), "ho_old_mae_oi": f2(hz["OI_count_MAE"]),
        "long_side": spec["tiles"]["long_side"], "tile": spec["tiles"]["tile"], "overlap": spec["tiles"]["overlap"],
        "epochs": spec["epochs"], "close_mosaic": spec["close_mosaic"], "batch": prod["train_kwargs"]["batch"],
        "seed": spec["seed"], "n_train_tiles": prod["n_train_samples"],
        "gpu": prod["versions"]["gpu"], "ultralytics": prod["versions"]["ultralytics"], "torch": prod["versions"]["torch"],
        "train_hours": f"{prod['seconds']['train'] / 3600:.1f}", "holdout_train_hours": f"{hrun['seconds']['train'] / 3600:.1f}",
        "onnx_same_counts": chk["agreement"]["images_same_counts"], "onnx_images": chk["agreement"]["images"],
        "onnx_boxes_matched": chk["agreement"]["ref_boxes_matched"], "onnx_boxes": chk["agreement"]["ref_boxes"],
        "cpu_sec_median": f"{chk['seconds_per_image']['median']:.1f}", "cpu_sec_p90": f"{chk['seconds_per_image']['p90']:.1f}",
        "ort": chk["ort"],
        **insect_px(args.data, args.folds),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "_variables.yml").write_text(yaml.safe_dump(v, sort_keys=True, allow_unicode=True))
    tables = args.out / "tables"
    tables.mkdir(exist_ok=True)
    (tables / "cv.md").write_text(table_cv(s))
    (tables / "paired.md").write_text(table_paired(corr))
    (tables / "holdout.md").write_text(table_holdout(s))
    print(yaml.safe_dump(v, sort_keys=True, allow_unicode=True))


if __name__ == "__main__":
    main()
