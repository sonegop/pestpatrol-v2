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


def pct(t) -> str:
    """Relative change and interval in percent. One decimal: the inputs are stored with 3 decimals, so whole percents would round twice."""
    m, lo, hi = (100 * x for x in t)
    return f"{m:+.1f}% (95% CI {lo:+.1f}% to {hi:+.1f}%)"


def pct_short(t) -> str:
    return f"{100 * t[0]:+.1f}%"


def pct_cell(t) -> str:
    m, lo, hi = (100 * x for x in t)
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def ci_cell(t) -> str:
    return f"{f3(t[0])} [{f3(t[1])}, {f3(t[2])}]"


def ci_val(t, fmt=f3) -> str:
    m, lo, hi = t
    return f"{fmt(m)} (95% CI {fmt(lo)} to {fmt(hi)})"


def and_list(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def followup_vars(fu: Path) -> dict:
    """Variables from results/summary/followup (scripts/followup): cross-fitted CV numbers, seeds, flips and quarter-turns, Dho et al. images."""
    j = {f.stem: json.loads(f.read_text()) for f in fu.glob("*.json")}
    v: dict[str, Any] = {}
    # stored CV models at cross-fitted thresholds (each fold's thresholds chosen on the other nine)
    m, ch = j["cv_models"]["models"], j["cv_models"]["relative change of the macro count error against v2"]
    for key, name in (("v2", "new"), ("2024 recipe", "ref"), ("YOLO26l", "big"), ("distilled", "kd")):
        x = m[key]
        v |= {f"xf_{name}_mae": f3(x["MAE macro"]), f"xf_{name}_mae_st": f2(x["MAE ST"]), f"xf_{name}_mae_oi": f2(x["MAE OI"]),
              f"xf_{name}_f1_st": f3(x["F1 ST"]), f"xf_{name}_f1_oi": f3(x["F1 OI"]),
              f"xf_{name}_fp_st": f2(x["false ST per empty trap"]), f"xf_{name}_fp_oi": f2(x["false OI per empty trap"])}
    for key, name in (("2024 recipe", "ref"), ("YOLO26l", "big"), ("distilled", "kd")):
        v[f"xf_{name}_change"] = pct(ch[key])
    thr = np.array(m["v2"]["thresholds ST, OI by fold"])
    v |= {"xf_thr_st": f"{thr[:, 0].min():.2f} to {thr[:, 0].max():.2f}", "xf_thr_oi": f"{thr[:, 1].min():.2f} to {thr[:, 1].max():.2f}"}
    # CV of flips and quarter-turns against v2, 2 seeds each
    cs = j["cv_score"]["original labels"]
    own, rec = cs["own thresholds"], cs["own thresholds"]["recipes"]
    for r in ("v2", "turns"):
        x = rec[r]
        v |= {f"cvf_{r}_mae": f3(x["MAE macro"]["mean"]), f"cvf_{r}_mae_seeds": and_list(f3(s) for s in x["MAE macro"]["seeds"]),
              f"cvf_{r}_f1_st": f3(x["F1 ST"]["mean"]), f"cvf_{r}_f1_oi": f3(x["F1 OI"]["mean"]),
              f"cvf_{r}_fp_st": f3(x["false per empty trap, ST"]["mean"]), f"cvf_{r}_fp_st_max": f3(max(x["false per empty trap, ST"]["seeds"])),
              f"cvf_{r}_map50_seeds": and_list(f3(s) for s in cs["mAP50, pooled folds"][r]["seeds"])}
    v |= {"cvf_change": pct(own["count error, all images"]["macro"]["relative change"]),
          "cvf_change_st": pct(own["count error, all images"]["ST"]["relative change"]),
          "cvf_change_oi": pct(own["count error, all images"]["OI"]["relative change"]),
          "cvf_change_fixed": pct(cs["thresholds of v2 (beside, not in the rule)"]["count error, all images"]["macro"]["relative change"]),
          "cvf_change_corr": pct(j["cv_score"]["corrected labels, undecided left out"]["own thresholds"]["count error, all images"]["macro"]["relative change"]),
          "cvf_rules": len(own["decision rule"]), "cvf_rules_failed": sum(not ok for ok in own["decision rule"].values()),
          "cvf_v2_seed_rel": f"{100 * abs(rec['v2']['MAE macro']['seeds'][1] / rec['v2']['MAE macro']['seeds'][0] - 1):.0f}%"}
    man = {r: json.loads((fu.parents[1] / "followup/screen" / f"{r}_s42/manifest.json").read_text()) for r in ("turns", "turns_turin")}
    k = man["turns_turin"]["train_kwargs"]
    v |= {"sc_own_tiles": man["turns"]["own_tiles"], "sc_dho_tiles": man["turns_turin"]["turin_tiles"], "sc_tt_epochs": k["epochs"],
          "sc_tt_close_mosaic": k["close_mosaic"], "sc_tt_warmup": k["warmup_epochs"], "sc_warmup": man["turns"]["train_kwargs"]["warmup_epochs"]}
    # training screen on the March-2024 hold-out, 3 seeds, v2's thresholds
    o, c = j["screen_score"]["March-2024 hold-out"]["original labels"], j["screen_checks"]
    sparse = next(k for k in c if k.startswith("without the traps"))
    for r, name in (("v2", "v2"), ("turns", "turns"), ("turns_turin", "tt")):
        x = o["recipes"][r]["MAE macro"]
        v |= {f"sc_{name}_mae": f3(x["mean"]), f"sc_{name}_mae_seeds": and_list(f3(s) for s in x["seeds"])}
    rel = o["relative change of the macro count error"]
    v |= {"sc_turns_change": pct(rel["turns vs v2"]), "sc_tt_change": pct(rel["turns_turin vs v2"]), "sc_tt_vs_turns": pct(rel["turns_turin vs turns"]),
          "sc_tt_vs_turns_st": pct(c["all scans"]["ST"]["relative change"]["turns_turin vs turns"]),
          "sc_dense": c["dense traps only"]["scans"], "sc_dense_oi": c["dense traps only"]["insects ST, OI"][1],
          "sc_hold_oi": c["all scans"]["insects ST, OI"][1], "sc_sparse_n": c[sparse]["scans"],
          "sc_gain_share": f"{100 * c['share of the macro gain over v2 that comes from the dense traps']['turns']:.0f}%",
          "sc_turns_change_sparse": pct(c[sparse]["macro"]["relative change"]["turns vs v2"])}
    d = j["screen_score"]["Turin reserved part"]["all 185, shipped size"]
    v |= {f"scd_{name}_mae": f3(d["recipes"][r]["MAE macro"]["mean"]) for r, name in (("v2", "v2"), ("turns", "turns"), ("turns_turin", "tt"))}
    v |= {"scd_zero": f3(d["recipes"]["v2"]["zero-count MAE macro"]["mean"]), "scd_days": d["capture days"],
          "scd_tt_minus_turns": ci_val(d["turns_turin minus turns"]["MAE macro"]), "scd_turns_minus_v2": ci_val(d["turns minus v2"]["MAE macro"])}
    tt = d["recipes"]["turns_turin"]["mAP50"]
    v |= {"scd_tt_map50": f3(tt["mean"]), "scd_tt_map50_range": f"{f3(min(tt['seeds']))} to {f3(max(tt['seeds']))}",
          "scd_turns_map50": f3(d["recipes"]["turns"]["mAP50"]["mean"])}
    # frozen v2 on the images of Dho et al., run once
    t = j["turin_test"]
    a, sh = t["all"], t["all"]["shipped"]
    v |= {"ext_images": a["images"], "ext_days": a["capture days"], "ext_empty": a["empty images"], "ext_st": a["ST"], "ext_oi": a["OI"],
          "ext_open": t["open (train + validation)"]["images"], "ext_reserved": t["reserved (test)"]["images"],
          "ext_mae": ci_val(sh["MAE macro"]), "ext_zero": f3(sh["zero-count MAE macro"][0]), "ext_map50": f3(sh["mAP50"]), "ext_map": f3(sh["mAP50_95"]),
          "ext_native_change": ci_val(a["native minus shipped"]["MAE macro"]), "ext_sec": f"{t['seconds']['shipped'] / a['images']:.1f}",
          "ext_res_map50": f3(t["reserved (test)"]["shipped"]["mAP50"]), "ext_res_map": f3(t["reserved (test)"]["shipped"]["mAP50_95"])}
    for n in ("ST", "OI"):
        k = n.lower()
        v |= {f"ext_mae_{k}": f2(sh[f"MAE {n}"][0]), f"ext_bias_{k}": f2(sh[f"bias {n}"][0]), f"ext_f1_{k}": f3(sh[f"F1 {n}"][0]),
              f"ext_prec_{k}": f2(sh[f"precision {n}"][0]), f"ext_rec_{k}": f2(sh[f"recall {n}"][0]), f"ext_fp_{k}": f2(sh[f"false {n} per empty image"][0])}
    # why insects are missed (open part only)
    e = j["turin_errors"]["shipped"]
    for n in ("ST", "OI"):
        k, fate, lab = n.lower(), e["labelled insects"][n], e["labelled"][n]
        v |= {f"err_{k}_n": lab, f"err_{k}_found": f"{100 * fate['found'] / lab:.0f}%", f"err_{k}_below": f"{100 * fate['seen, below the threshold'] / lab:.0f}%",
              f"err_{k}_unseen": f"{100 * fate['not seen at all'] / lab:.0f}%",
              f"err_{k}_below_median": f2(e["confidence of those seen below the threshold"][n]["quartiles"][1]),
              f"err_{k}_f1_iou01": f3(e["F1 by matching IoU"][n]["IoU 0.1"]), f"err_{k}_f1_iou05": f3(e["F1 by matching IoU"][n]["IoU 0.5"]),
              f"err_{k}_as_other": f"{100 * fate['found as the other species'] / lab:.0f}%", f"err_{k}_area": f2(e["predicted / labelled box area (quartiles)"][n][1])}
    # hold-out details
    h = j["ruler"]["without the 4 dense OI traps"]
    v |= {"ho_sparse_f1_oi": f3(h["D"]["OI_F1"]), "ho_sparse_oi": h["n_OI_left"],
          **{f"ho_{name}_change": pct(j["cv_models"]["hold-out, thresholds of record"]["relative change of the macro count error against v2"][key])
             for key, name in (("YOLO26l", "big"), ("distilled", "kd"))}}
    rs = j["rescore"]
    v |= {"rs_added_st": rs["labels"]["corrected, undecided left out"]["ST"] - rs["labels"]["original"]["ST"],
          "rs_added_oi": rs["labels"]["corrected, undecided left out"]["OI"] - rs["labels"]["original"]["OI"],
          "rs_ho_mae": f3(rs["hold-out | original"]["D v2"]["MAE macro"]), "rs_ho_mae_corr": f3(rs["hold-out | corrected, undecided left out"]["D v2"]["MAE macro"])}
    review = json.loads((fu.parents[1] / "followup/label_review.json").read_text()).values()
    v |= {"rv_n": len(review), "rv_unsure": sum(r["final"] == "unsure" for r in review),
          **{f"rv_{k}": sum(r["kind"] == k for r in review) for k in ("add", "species", "remove")}}
    v |= {"xf_ref_change_s": f"{100 * ch['2024 recipe'][0]:.1f}%", "sc_turns_change_s": pct_short(rel["turns vs v2"]),
          "cvf_change_s": pct_short(own["count error, all images"]["macro"]["relative change"]), "ext_mae_v": f3(sh["MAE macro"][0])}
    return v


def table_external(fu: Path) -> str:
    """Frozen v2 on all images of Dho et al. (2026), once; intervals from resampling capture days."""
    a = json.loads((fu / "turin_test.json").read_text())["all"]
    lines = ["| Model | Count error [95% CI] | F1 ST / OI | Precision ST / OI | Recall ST / OI | mAP50 |", sep(30, 22, 14, 12, 12, 7)]
    for key, name in (("shipped", "**PEST PATROL v2, as released (3072 px)**"), ("native", "PEST PATROL v2, native size (1280 or 640 px)")):
        x = a[key]
        lines.append(f"| {name} | {ci_cell(x['MAE macro'])} | {f3(x['F1 ST'][0])} / {f3(x['F1 OI'][0])} | {f2(x['precision ST'][0])} / {f2(x['precision OI'][0])} | "
                     f"{f2(x['recall ST'][0])} / {f2(x['recall OI'][0])} | {f3(x['mAP50'])} |")
    lines.append(f"| A counter that always says zero | {ci_cell(a['shipped']['zero-count MAE macro'])} | - | - | - | - |")
    return "\n".join(lines) + "\n"


def alternatives(fu: Path) -> list[dict[str, Any]]:
    """Every change tested against v2: mean count error (mean of ST and OI per trap) of reference and change, relative change [mean, lo, hi]."""
    j = {f.stem: json.loads(f.read_text()) for f in fu.glob("*.json")}
    m, ho = j["cv_models"], j["cv_models"]["hold-out, thresholds of record"]
    sc = j["screen_score"]["March-2024 hold-out"]["original labels"]
    cv = j["cv_score"]["original labels"]["own thresholds"]["count error, all images"]["macro"]
    rel = "relative change of the macro count error against v2"
    rows = []
    for key, what in (("2024 recipe", "2024 recipe (YOLOv8s, whole image)"), ("YOLO26l", "YOLO26l"), ("distilled", "YOLO26s distilled from YOLO26l")):
        rows.append({"change": what, "evaluation": "grouped CV", "seeds": 1, "ref": m["models"]["v2"]["MAE macro"], "new": m["models"][key]["MAE macro"], "rel": m[rel][key]})
        rows.append({"change": what, "evaluation": "hold-out", "seeds": 1, "ref": ho["models"]["v2"]["MAE macro"], "new": ho["models"][key]["MAE macro"], "rel": ho[rel][key]})
    rows.append({"change": "Flips and quarter-turns", "evaluation": "hold-out (screen)", "seeds": 3, "ref": sc["recipes"]["v2"]["MAE macro"]["mean"],
                 "new": sc["recipes"]["turns"]["MAE macro"]["mean"], "rel": sc["relative change of the macro count error"]["turns vs v2"]})
    rows.append({"change": "Flips and quarter-turns", "evaluation": "grouped CV", "seeds": 2, "ref": cv["v2"], "new": cv["turns"], "rel": cv["relative change"]})
    rows.append({"change": "Open images of Dho et al. added (reference: flips and quarter-turns)", "evaluation": "hold-out (screen)", "seeds": 3,
                 "ref": sc["recipes"]["turns"]["MAE macro"]["mean"], "new": sc["recipes"]["turns_turin"]["MAE macro"]["mean"],
                 "rel": sc["relative change of the macro count error"]["turns_turin vs turns"]})
    return rows


def table_alternatives(fu: Path) -> str:
    lines = ["| Change | Evaluation | Seeds | Count error, reference / change | Relative change, % [95% CI] |", sep(36, 14, 6, 18, 22)]
    lines += [f"| {r['change']} | {r['evaluation']} | {r['seeds']} | {f3(r['ref'])} / {f3(r['new'])} | {pct_cell(r['rel'])} |" for r in alternatives(fu)]
    return "\n".join(lines) + "\n"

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
    ap.add_argument("--followup", type=Path, default=ROOT / "results/summary/followup", help="outputs of scripts/followup")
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
        **followup_vars(args.followup),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "_variables.yml").write_text(yaml.safe_dump(v, sort_keys=True, allow_unicode=True))
    tables = args.out / "tables"
    tables.mkdir(exist_ok=True)
    (tables / "cv.md").write_text(table_cv(s))
    (tables / "paired.md").write_text(table_paired(corr))
    (tables / "holdout.md").write_text(table_holdout(s))
    (tables / "external.md").write_text(table_external(args.followup))
    (tables / "alternatives.md").write_text(table_alternatives(args.followup))
    print(yaml.safe_dump(v, sort_keys=True, allow_unicode=True))


if __name__ == "__main__":
    main()
