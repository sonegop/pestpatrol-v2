"""Train one candidate on one split, predict that split's test images, write predictions + manifest.

  python scripts/train_run.py --candidate D_26s_tile3072 --split f3 \
      --candidates configs/candidates.yaml --folds configs/folds.csv \
      --data <orig data> --tiles-root <pool> --weights-cache <dir> --out <runs root> [--smoke]

Distillation: a candidate with `teacher: <candidate>` (and optional `kd: {cls, box}`) is trained
with that teacher's checkpoint for the *same split* (so the teacher never saw the test images).

Splits: f1..f10 (grouped CV fold k is the test set), holdout (train 2023 images, test the
March-2024 scans), all (train on all 615 images; no test set: the production model).
No checkpoint selection: Ultralytics runs with val=False, so it validates only after the last
epoch and the test images never influence training; last.pt is the evaluated model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.predict import dets_to_json, predict_full, predict_sliced  # noqa: E402
from ppv2.tiling import TileSpec  # noqa: E402

TRAIN_KEYS = {"epochs", "batch", "imgsz", "seed", "workers", "cache", "close_mosaic", "optimizer",
              "lr0", "lrf", "cos_lr", "mosaic", "mixup", "copy_paste", "scale", "degrees", "flipud",
              "fliplr", "hsv_h", "hsv_s", "hsv_v", "translate", "multi_scale", "warmup_epochs"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_names(folds_csv: Path, split: str) -> tuple[list[str], list[str]]:
    rows = list(csv.DictReader(open(folds_csv)))
    if split == "all":
        return [r["image"] for r in rows], []
    if split == "holdout":
        return ([r["image"] for r in rows if r["holdout"] == "train"],
                [r["image"] for r in rows if r["holdout"] == "test"])
    if split.startswith("f") and split[1:].isdigit():
        k = split[1:]
        return [r["image"] for r in rows if r["fold"] != k], [r["image"] for r in rows if r["fold"] == k]
    raise ValueError(f"unknown split '{split}'")


def link_set(dst: Path, pairs: list[tuple[Path, Path]]) -> None:
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    for img, lbl in pairs:
        (dst / "images" / img.name).symlink_to(img)
        (dst / "labels" / lbl.name).symlink_to(lbl)


def dataset_pairs(names: list[str], mode: str, data: Path, tiles: Path | None) -> list[tuple[Path, Path]]:
    if mode == "full":
        return [(data / "images" / n, data / "labels" / f"{Path(n).stem}.txt") for n in names]
    wanted = set(names)
    rows = [r for r in csv.DictReader(open(tiles / "index.csv")) if r["image"] in wanted]
    if {r["image"] for r in rows} != wanted:
        raise ValueError(f"tile pool {tiles} lacks tiles for some images")
    return [(tiles / "images" / f"{r['tile']}.jpg", tiles / "labels" / f"{r['tile']}.txt") for r in rows]


def attach_teacher(teacher_pt: Path, kd: dict):
    """Callback factory: wrap the student's criterion with the distillation loss at train start
    (after the EMA copy exists, so the teacher is never saved inside the student checkpoint)."""

    def _cb(trainer) -> None:
        from ultralytics import YOLO
        from ultralytics.utils.torch_utils import unwrap_model

        from ppv2.distill import DistillCriterion, KDWeights

        student = unwrap_model(trainer.model)
        teacher = YOLO(str(teacher_pt)).model.to(trainer.device).float()
        student.criterion = DistillCriterion(
            student.init_criterion(), teacher, student.model[-1].reg_max, teacher.model[-1].reg_max,
            student.args, KDWeights(**kd))
        n_base = len(trainer.loss_names)
        trainer.loss_names = (*trainer.loss_names, "kd_box", "kd_cls")

        def _drop_kd_items(tr) -> None:
            # Validation runs the EMA copy with the plain criterion and sizes its loss accumulator
            # from trainer.loss_items: give it the base items only (tloss keeps the KD columns).
            tr.loss_items = tr.loss_items[:n_base]

        trainer.add_callback("on_train_epoch_end", _drop_kd_items)
        print(f"distillation: teacher {teacher_pt} attached (reg_max s={student.model[-1].reg_max}, "
              f"t={teacher.model[-1].reg_max}, kd={kd})")

    return _cb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tiles-root", type=Path, required=True)
    ap.add_argument("--weights-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 10%% of the data, 6 test images")
    args = ap.parse_args()
    for k in ("candidates", "folds", "data", "tiles_root", "weights_cache", "out"):
        setattr(args, k, getattr(args, k).resolve())  # the run later chdirs into its own directory

    cfg = yaml.safe_load(open(args.candidates))
    spec = {**cfg["defaults"], **cfg["candidates"][args.candidate]}
    root = args.out / "smoke" if args.smoke else args.out
    run = root / args.candidate / args.split
    if (run / "manifest.json").exists():  # written last: marks a complete run
        print(f"{run} already complete; skipping")
        return

    train, test = split_names(args.folds, args.split)
    tiles = None
    if spec["mode"] == "tiles":
        ts = TileSpec(**spec["tiles"])
        tiles = args.tiles_root / f"tiles_{ts.tag}"
    if run.exists():
        shutil.rmtree(run)  # an interrupted earlier attempt of this same run
    ds = run / "data"
    link_set(ds / "train", dataset_pairs(train, spec["mode"], args.data, tiles))
    val_names = test if test else train[:20]
    link_set(ds / "val", dataset_pairs(val_names, spec["mode"], args.data, tiles))
    (ds / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(ds), "train": "train/images", "val": "val/images", "names": {0: "ST", 1: "OI"}}))

    from ultralytics import YOLO
    import torch
    import ultralytics

    os.chdir(run)  # Ultralytics' AMP check loads yolo26n.pt from the working directory
    amp_w = args.weights_cache / "yolo26n.pt"
    if amp_w.exists() and not Path("yolo26n.pt").exists():
        Path("yolo26n.pt").symlink_to(amp_w)

    teacher_pt = None
    if "teacher" in spec:
        teacher_pt = root / spec["teacher"] / args.split / "train" / "weights" / "last.pt"
        if not teacher_pt.exists():
            raise FileNotFoundError(f"teacher checkpoint missing for this split: {teacher_pt}")

    train_kw = {k: v for k, v in spec.items() if k in TRAIN_KEYS}
    if args.smoke:
        train_kw.update(epochs=1, cache=False, batch=4, workers=2)
    # Ultralytics sizes its loader from os.cpu_count() (the whole node); cap it at the CPUs SLURM gave us.
    n_cpus = len(os.sched_getaffinity(0))
    train_kw["workers"] = min(train_kw.get("workers", 8), n_cpus)
    t0 = time.time()
    model = YOLO(str(args.weights_cache / spec["weights"]))
    if teacher_pt is not None:
        model.add_callback("on_train_start", attach_teacher(teacher_pt, spec.get("kd", {})))
    model.train(data=str(ds / "data.yaml"), project=str(run), name="train", exist_ok=True,
                val=False, patience=0, plots=False, deterministic=True,
                fraction=0.1 if args.smoke else 1.0, **train_kw)
    t_train = time.time() - t0
    last = run / "train" / "weights" / "last.pt"

    t1 = time.time()
    preds = {}
    if test:
        det = YOLO(str(last))
        paths = [args.data / "images" / n for n in (test[:6] if args.smoke else test)]
        preds = (predict_sliced(det, paths, ts, batch=spec.get("pred_batch", 16)) if spec["mode"] == "tiles"
                 else predict_full(det, paths, spec["imgsz"], batch=8))
        (run / "predictions.json").write_text(json.dumps(dets_to_json(preds)))
    t_pred = time.time() - t1

    manifest = dict(
        candidate=args.candidate, split=args.split, spec=spec, smoke=args.smoke,
        n_train_images=len(train), n_test_images=len(preds), n_train_samples=len(list((ds / "train" / "images").iterdir())),
        teacher_last_pt_sha256=sha256(teacher_pt) if teacher_pt else None,
        weights_init=spec["weights"], weights_init_sha256=sha256(args.weights_cache / spec["weights"]),
        last_pt=str(last), last_pt_sha256=sha256(last),
        folds_csv_sha256=sha256(args.folds), candidates_yaml_sha256=sha256(args.candidates),
        code_sha256={p.name: sha256(p) for p in sorted((Path(__file__).resolve().parents[1] / "src" / "ppv2").glob("*.py"))},
        versions=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                      ultralytics=ultralytics.__version__,
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        train_kwargs=train_kw, cpus=n_cpus,
        slurm=dict(job=os.environ.get("SLURM_JOB_ID"), array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
                   node=os.environ.get("SLURMD_NODENAME")),
        seconds=dict(train=round(t_train), predict=round(t_pred)),
    )
    (run / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.rmtree(ds)  # symlink farm only
    print(json.dumps(manifest["seconds"]), "->", run)


if __name__ == "__main__":
    main()
