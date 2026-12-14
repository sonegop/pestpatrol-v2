"""Build the PEST PATROL v2 handover package (ONNX model + standalone module + README).

Two stages, so the README can cite the check of the exact ONNX file it ships:

  # 1. export the production weights to ONNX, embed tile spec and thresholds, copy the module
  python scripts/build_handover.py export --run-dir <runs/D_26s_tile3072/all> \
      --summary outputs/summary/summary.json --out outputs/handover/pestpatrol_v2
  # 2. check ONNX (CPU) against PyTorch on all images
  python scripts/check_onnx.py --onnx outputs/handover/pestpatrol_v2/pestpatrol_v2_yolo26s_tiles.onnx \
      --split all --pt <run-dir>/train/weights/last.pt ... --out outputs/handover/pestpatrol_v2/check_all.json
  # 3. README from summary.json, manifest.json and the check report
  python scripts/build_handover.py readme --summary outputs/summary/summary.json --out outputs/handover/pestpatrol_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ppv2.dataset import CLASSES  # noqa: E402

CANDIDATE = "D_26s_tile3072"
REFERENCE = "A_v8s_full1280"
DEPLOYED = "Z_deployed_v8m640"
ONNX_NAME = "pestpatrol_v2_yolo26s_tiles.onnx"
MODULE = ROOT / "src" / "pestpatrol_tiled.py"
N_IMAGES = 615
MAX_DET = 1000  # lab traps can hold > 300 insects per tile


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return dict(commit=run("rev-parse", "HEAD"), dirty=bool(run("status", "--porcelain", "--", ".")))


def check_run(run_dir: Path) -> dict:
    """The production training manifest, validated."""
    m = json.loads((run_dir / "manifest.json").read_text())
    last = run_dir / "train" / "weights" / "last.pt"
    problems = [p for p, ok in [
        (f"candidate {m['candidate']} != {CANDIDATE}", m["candidate"] == CANDIDATE),
        (f"split {m['split']} != all", m["split"] == "all"),
        (f"n_train_images {m['n_train_images']} != {N_IMAGES}", m["n_train_images"] == N_IMAGES),
        ("smoke run", not m["smoke"]),
        ("last.pt checksum differs from the training manifest", last.exists() and sha256(last) == m["last_pt_sha256"]),
    ] if not ok]
    if problems:
        raise ValueError(f"{run_dir}: " + "; ".join(problems))
    return m


def export(args) -> None:
    import onnx
    import ultralytics
    from ultralytics import YOLO

    m = check_run(args.run_dir)
    s = json.loads(args.summary.read_text())
    thr = {CLASSES[int(c)]: float(t) for c, t in s["thresholds"][CANDIDATE].items()}
    tiles = m["spec"]["tiles"]
    last = args.run_dir / "train" / "weights" / "last.pt"
    args.out.mkdir(parents=True, exist_ok=True)

    tmp = Path(YOLO(str(last)).export(format="onnx", imgsz=tiles["tile"], dynamic=True, batch=16,
                                      max_det=MAX_DET, simplify=True, device="cpu"))
    model = onnx.load(str(tmp))
    meta = dict(pestpatrol_tile_spec=json.dumps(tiles), pestpatrol_thresholds=json.dumps(thr),
                pestpatrol_model=f"PEST PATROL v2: {CANDIDATE} trained on all {N_IMAGES} images",
                pestpatrol_last_pt_sha256=m["last_pt_sha256"])
    for k, v in meta.items():
        model.metadata_props.add(key=k, value=v)
    out_onnx = args.out / ONNX_NAME
    onnx.save(model, str(out_onnx))
    tmp.unlink()
    shutil.copy2(MODULE, args.out / MODULE.name)

    outs = [[d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim] for o in model.graph.output]
    if outs != [["batch", MAX_DET, 6]]:
        raise ValueError(f"unexpected ONNX output shape {outs}: expected end-to-end (batch, {MAX_DET}, 6)")
    manifest = dict(
        files={p.name: sha256(p) for p in (out_onnx, args.out / MODULE.name)},
        onnx=dict(metadata=meta, outputs=outs, opset=[o.version for o in model.opset_import],
                  exported_with=dict(ultralytics=ultralytics.__version__, onnx=onnx.__version__)),
        thresholds=thr, tile_spec=tiles, git=git_state(), training=m,
        summary_sha256=sha256(args.summary),
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["files"], indent=1))


def cv_block(s: dict, cand: str) -> dict:
    folds = sorted({k.split("|")[1] for k in s["cv"] if k.startswith(f"{cand}|")}, key=lambda f: int(f[1:]))
    vals = {m: [s["cv"][f"{cand}|{f}"][m] for f in folds] for m in ("mAP50", "mAP50_95")}
    return dict(folds=len(folds), **{m: (float(np.mean(v)), float(np.std(v, ddof=1))) for m, v in vals.items()})


def readme(args) -> None:
    man = json.loads((args.out / "manifest.json").read_text())
    s = json.loads(args.summary.read_text())
    chk = json.loads((args.out / "check_all.json").read_text())
    onnx_sha = man["files"][ONNX_NAME]
    if chk["onnx_sha256"] != onnx_sha or sha256(args.out / ONNX_NAME) != onnx_sha:
        raise ValueError("check_all.json, manifest.json and the ONNX file do not refer to the same model")
    if man["summary_sha256"] != sha256(args.summary):
        raise ValueError(f"{args.summary} changed since the export")

    cv, ref = cv_block(s, CANDIDATE), cv_block(s, REFERENCE)
    pr = s["paired"][f"{CANDIDATE} - {REFERENCE}"]
    d50, d95 = pr["mAP50"], pr["mAP50_95"]  # stored by summarize.py as (mean, 95% CI low, high)
    if len(pr["folds"]) != cv["folds"]:
        raise ValueError(f"paired contrast covers {len(pr['folds'])} folds, CV table {cv['folds']}")
    oof, hd, hz = s["oof"][CANDIDATE], s["holdout"][CANDIDATE], s["holdout"][DEPLOYED]
    ag, sec = chk["agreement"], chk["seconds_per_image"]
    srv = {n: json.loads((args.server_eval / f"server_model_holdout_{n}.json").read_text())["accuracy"]
           for n in ("as_is", "fixed")}  # scripts/eval_server_model.py
    thr = man["thresholds"]
    tr = man["training"]
    f = lambda x: f"{x:.3f}"  # noqa: E731
    ci = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"  # noqa: E731

    text = f"""# PEST PATROL v2 detector: handover for DigiAgriApp

Detects and counts *Scaphoideus titanus* (ST) and *Orientus ishidae* (OI) on yellow sticky-trap
photos. Replaces the model behind `onnx_insect_prediction` in digiagriapp-server
(`src/remotesensing`). Runs on CPU with the server's existing dependencies (onnxruntime, numpy,
OpenCV).

## Files

| file | what | sha256 |
|---|---|---|
| `{ONNX_NAME}` | YOLO26s, fp32 ONNX (opset {man['onnx']['opset'][0]}), dynamic batch/size, end-to-end (no NMS needed) | `{onnx_sha[:16]}…` |
| `pestpatrol_tiled.py` | tiled inference, standalone (numpy, OpenCV, onnxruntime) | `{man['files']['pestpatrol_tiled.py'][:16]}…` |
| `manifest.json` | checksums, training run, versions, git commit | |
| `check_all.json` | ONNX (CPU) vs PyTorch check on all {N_IMAGES} images | |

## Integration in digiagriapp-server

1. Copy `{ONNX_NAME}` to `src/remotesensing/ai_models/` and `pestpatrol_tiled.py` to
   `src/remotesensing/`.
2. In `src/remotesensing/views.py`, call the tiled function instead of `onnx_insect_prediction`.
   It takes the same arguments (RGB `numpy` image, as the view already passes) and returns the same
   values (annotated JPEG bytes, ST count, OI count); it writes the YOLO label file to
   `<out_path>/labels/<name>` like the current function:

```python
from .pestpatrol_tiled import onnx_insect_prediction_tiled

model_path = os.path.join("ai_models", "{ONNX_NAME}")
boxed_image, st_detections, oi_detections = onnx_insect_prediction_tiled(
    os.path.join(this_dir, model_path), img, settings.IMAGE_AI_PATH,
    f"{{field}}_{{data['time'].replace(' ', '_')}}.txt",
)
```

The model file carries its settings in the ONNX metadata, read by the module: tiles
`{json.dumps(man['tile_spec'])}` and per-class confidence thresholds `{json.dumps(thr)}`. Do not
add a confidence or NMS step on top. The session is cached per model path, so the model loads
once per worker process; onnxruntime uses all physical cores by default
(`load_session(path, threads=N)` to limit it).

How it works: the photo is rescaled to a long side of {man['tile_spec']['long_side']} px and cut into
{man['tile_spec']['tile']} px tiles overlapping by {man['tile_spec']['overlap']} px; boxes on interior tile
borders are dropped, a whole-image view adds only objects larger than half the overlap, and
class-wise NMS (IoU 0.5) merges the rest. The insects are small: at the old single 1280 px view
they shrink to a few pixels, which is what the tiling fixes.

**Speed**: {sec['median']:.2f} s per image median ({sec['p90']:.2f} s p90) on a laptop CPU
({chk['cpu']}, onnxruntime {chk['ort']}), for the {N_IMAGES} trap photos of the dataset.

**Note on the current function**: `onnx_insect_prediction` passes `[x1, y1, x2, y2]` boxes to
`cv2.dnn.NMSBoxes`, which expects `[x, y, w, h]`. Boxes then grow with their distance from the
image origin, so two separate insects close together far from the origin can be merged (checked
with OpenCV 4.13). Converting the boxes alone is not a fix: at the current IoU threshold of 0.9 a
correct NMS keeps duplicate boxes of the same insect, and on our hold-out the counts got worse
(OI mean count error {srv['as_is']['OI_count_MAE']:.2f} -> {srv['fixed']['OI_count_MAE']:.2f} per trap); the threshold would have to come down as well. The new
model does not use that call: it needs no NMS on a single view, and the module merges tiles itself.

## Model and validation

Recipe `{CANDIDATE}`: YOLO26s on tiles as above, {tr['spec']['epochs']} epochs, trained on all {N_IMAGES}
annotated images (Checola et al. 2024 dataset; Ultralytics {tr['versions']['ultralytics']},
torch {tr['versions']['torch']}). Chosen by a decision rule fixed before the results (model_v2 design spec,
decisions log 2026-12-14).

Grouped 10-fold cross-validation (near-duplicate trap photos kept in the same fold), same scorer for
all models:

| model | mAP50 | mAP50-95 |
|---|---|---|
| this recipe | {f(cv['mAP50'][0])} ± {f(cv['mAP50'][1])} | {f(cv['mAP50_95'][0])} ± {f(cv['mAP50_95'][1])} |
| paper recipe reproduced (YOLOv8s, full image 1280) | {f(ref['mAP50'][0])} ± {f(ref['mAP50'][1])} | {f(ref['mAP50_95'][0])} ± {f(ref['mAP50_95'][1])} |
| paired difference, {cv['folds']} folds (95% CI) | {ci(d50)} | {ci(d95)} |

At the thresholds above, pooled out-of-fold predictions: F1 ST {f(oof['ST_F1'])}, OI {f(oof['OI_F1'])};
mean absolute count error per trap ST {oof['ST_count_MAE']:.2f}, OI {oof['OI_count_MAE']:.2f}; false
detections per empty trap ST {oof['ST_FP_per_empty_image']:.2f}, OI {oof['OI_FP_per_empty_image']:.2f}.

Temporal hold-out (trained on the 2023 images only, tested on the March-2024 scans), against the
YOLOv8m model in `Deliverable/Smarttrap/weights/best.pt`:

| | this recipe | previous best.pt |
|---|---|---|
| mAP50 | {f(hd['mAP50'])} | {f(hz['mAP50'])} |
| F1 ST / OI | {f(hd['ST_F1'])} / {f(hd['OI_F1'])} | {f(hz['ST_F1'])} / {f(hz['OI_F1'])} |
| count error per trap ST / OI | {hd['ST_count_MAE']:.2f} / {hd['OI_count_MAE']:.2f} | {hz['ST_count_MAE']:.2f} / {hz['OI_count_MAE']:.2f} |
| false detections per empty trap ST / OI | {hd['ST_FP_per_empty_image']:.2f} / {hd['OI_FP_per_empty_image']:.2f} | {hz['ST_FP_per_empty_image']:.2f} / {hz['OI_FP_per_empty_image']:.2f} |

The model now in digiagriapp-server (`scaphoideus_orientus_detection.onnx`, exported 2024-06-28)
was very likely trained on most of these March-2024 scans (its 10-fold split was drawn from the
whole image folder), so it cannot be scored on this hold-out; the cross-validated comparison with
the paper recipe above is the fair one.

**ONNX check** (this exact file, CPU, against the PyTorch model on all {N_IMAGES} images, which are its
training images, so this checks the export, not accuracy): per-image ST/OI counts identical on
{ag['images_same_counts']}/{ag['images']} images (max difference {ag['max_abs_count_diff']}); {ag['ref_boxes_matched']}/{ag['ref_boxes']}
PyTorch boxes with confidence ≥ 0.25 found by the ONNX path at IoU ≥ 0.9, median confidence
difference {ag['median_abs_conf_diff']:.1e}.

Trained and exported with Ultralytics (AGPL-3.0). Code: model_v2 (git {man['git']['commit'][:10]}).
"""
    (args.out / "README.md").write_text(text)
    print(f"wrote {args.out / 'README.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("export", "readme"))
    ap.add_argument("--run-dir", type=Path, help="production run directory (export stage)")
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server-eval", type=Path, default=ROOT / "outputs" / "export",
                    help="directory with eval_server_model.py reports (readme stage)")
    args = ap.parse_args()
    if args.stage == "export":
        if args.run_dir is None:
            ap.error("export needs --run-dir")
        export(args)
    else:
        readme(args)


if __name__ == "__main__":
    main()
