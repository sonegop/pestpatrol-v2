"""Training screen on the hold-out split: v2, v2 + turns, v2 + turns + Turin. One recipe and seed per call.

  python screen_train.py --task 1..9 --data <orig data> --own-tiles <pool> --turin-tiles <pool> --turin <extracted subset> \
      --weights-cache <dir> --v2-checkpoint <D holdout last.pt> --out <runs> --results <small outputs> [--smoke]
Protocol: docs/superpowers/specs/2026-12-15-v3-detector-options.md, "Training screen". Training settings are those of D_26s_tile3072
(scripts/train_run.py); a recipe changes only what RECIPES says. The last checkpoint is evaluated, test images never influence training.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
from ppv2.predict import dets_to_json, predict_sliced  # noqa: E402
from ppv2.tiling import TileSpec  # noqa: E402
from train_run import dataset_pairs, link_set, sha256, split_names  # noqa: E402

V2 = TileSpec(3072, 1024, 320)
BASE = {"epochs": 60, "batch": 16, "imgsz": 1024, "close_mosaic": 5, "warmup_epochs": 3.0, "workers": 8, "cache": False, "optimizer": "auto"}
RECIPES = {"v2": {"flipud": 0.0, "transpose": 0.0, "turin": False},
           "turns": {"flipud": 0.5, "transpose": 0.5, "turin": False},
           "turns_turin": {"flipud": 0.5, "transpose": 0.5, "turin": True}}
# v2 with seed 42 was trained for the paper: task 9 only runs its stored checkpoint on the Turin reserved part (and again on the hold-out, as a check)
TASKS = {1: ("v2", 43), 2: ("turns", 42), 3: ("turns_turin", 42), 4: ("v2", 44), 5: ("turns", 43), 6: ("turns_turin", 43), 7: ("turns", 44), 8: ("turns_turin", 44),
         9: ("v2", 42)}
N_RESERVED = 185


class RandomTranspose:
    """Swap x and y with probability p. With both flips at 0.5 and p = 0.5, the 8 flips and quarter-turns are equally likely.

    Placed after the Ultralytics transforms, so empty tiles are turned too (the Albumentations hook of Ultralytics skips images without boxes)."""

    def __init__(self, p: float) -> None:
        self.p = p

    def __call__(self, labels: dict) -> dict:
        if random.random() >= self.p:
            return labels
        img, inst = labels["img"], labels["instances"]
        if img.shape[0] != img.shape[1]:
            raise ValueError(f"expected a square training image, got {img.shape}")
        inst.convert_bbox(format="xywh")
        inst.update(inst.bboxes[:, [1, 0, 3, 2]], inst.segments[..., ::-1] if len(inst.segments) else inst.segments)
        return {**labels, "img": np.ascontiguousarray(img.transpose(1, 0, 2)), "instances": inst}


def add_transpose(p: float) -> None:
    """Append RandomTranspose to the training transforms (rebuilt by Ultralytics also when mosaic is closed)."""
    import ultralytics.data.dataset as ud

    original = ud.v8_transforms

    def patched(*a, **k):
        t = original(*a, **k)
        t.append(RandomTranspose(p))
        return t

    ud.v8_transforms = patched


def schedule(n_own: int, n_all: int) -> dict:
    """Same number of optimiser steps as v2: epochs, warm-up and the epochs without mosaic shrink as the training set grows."""
    r = n_own / n_all
    return {"epochs": round(BASE["epochs"] * r), "close_mosaic": round(BASE["close_mosaic"] * r), "warmup_epochs": round(BASE["warmup_epochs"] * r, 2)}


def turin_pairs(pool: Path) -> list[tuple[Path, Path]]:
    rows = list(csv.DictReader(open(pool / "index.csv")))
    if any(r["image"].split("/")[0] not in {"train", "validation"} for r in rows):
        raise ValueError("reserved Turin images in the training pool")
    return [(pool / "images" / f"{r['tile']}.jpg", pool / "labels" / f"{r['tile']}.txt") for r in rows]


def predict_all(last: Path, march: list[Path], reserved: list[Path], out: Path) -> dict:
    import cv2
    from ultralytics import YOLO

    if len(reserved) != N_RESERVED and len(reserved) > 6:
        raise ValueError(f"{len(reserved)} reserved images")
    det, t0 = YOLO(str(last)), time.time()
    native = {p: TileSpec(max(cv2.imread(str(p)).shape[:2]), V2.tile, V2.overlap) for p in reserved}
    sets = {"march2024": lambda: predict_sliced(det, march, V2), "turin_shipped": lambda: predict_sliced(det, reserved, V2),
            "turin_native": lambda: {k: v for p, s in native.items() for k, v in predict_sliced(det, [p], s).items()}}
    for name, run in sets.items():
        (out / f"predictions_{name}.json").write_text(json.dumps(dets_to_json(run())))
    return {"predict": round(time.time() - t0)}


def train(recipe: str, seed: int, run: Path, args, split: str = "holdout") -> tuple[Path, dict]:
    from ultralytics import YOLO

    r = RECIPES[recipe]
    own_names, test = split_names(args.folds, split)
    own = dataset_pairs(own_names, "tiles", args.data, args.own_tiles)
    extra = turin_pairs(args.turin_tiles) if r["turin"] else []
    ds = run / "data"
    link_set(ds / "train", own + extra)
    link_set(ds / "val", dataset_pairs(test, "tiles", args.data, args.own_tiles))
    (ds / "data.yaml").write_text(json.dumps({"path": str(ds), "train": "train/images", "val": "val/images", "names": {0: "ST", 1: "OI"}}))
    os.chdir(run)  # the AMP check of Ultralytics loads yolo26n.pt from the working directory
    Path("yolo26n.pt").symlink_to(args.weights_cache / "yolo26n.pt")
    kw = {**BASE, **schedule(len(own), len(own) + len(extra)), "flipud": r["flipud"], "seed": seed}
    kw["workers"] = min(BASE["workers"], len(os.sched_getaffinity(0)))
    if args.smoke:
        kw |= {"epochs": 2, "close_mosaic": 1}
    if r["transpose"]:
        add_transpose(r["transpose"])
    t0 = time.time()
    YOLO(str(args.weights_cache / "yolo26s.pt")).train(data=str(ds / "data.yaml"), project=str(run), name="train", exist_ok=True, val=False, patience=0, plots=False,
                                                      deterministic=True, fraction=0.05 if args.smoke else 1.0, **kw)
    shutil.rmtree(ds)  # symlinks only
    return run / "train/weights/last.pt", {"train_kwargs": kw, "own_tiles": len(own), "turin_tiles": len(extra), "train_seconds": round(time.time() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=sorted(TASKS), required=True)
    for k in ("data", "own-tiles", "turin-tiles", "turin", "weights-cache", "v2-checkpoint", "out", "results"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--folds", type=Path, default=ROOT / "configs/folds.csv")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    recipe, seed = TASKS[args.task]
    tag = f"{recipe}_s{seed}"
    run, res = (args.out / ("smoke" if args.smoke else "") / tag).resolve(), (args.results / ("smoke" if args.smoke else "") / tag).resolve()
    if (res / "manifest.json").exists():  # written last
        print(f"{tag} already complete; skipping")
        return
    if run.exists():
        shutil.rmtree(run)  # an interrupted earlier attempt of this same run
    run.mkdir(parents=True)
    res.mkdir(parents=True, exist_ok=True)

    import torch
    import ultralytics

    last, info = (args.v2_checkpoint, {"reused": str(args.v2_checkpoint)}) if args.task == 9 else train(recipe, seed, run, args)
    march = [args.data / "images" / n for n in split_names(args.folds, "holdout")[1]]
    reserved = sorted(p for p in (args.turin / "images/test").iterdir() if p.suffix.lower() in {".png", ".jpg"})
    n = 4 if args.smoke else None
    info |= predict_all(last, march[:n], reserved[:n], res)
    manifest = {"recipe": recipe, "seed": seed, "settings": RECIPES[recipe], "smoke": args.smoke, **info, "last_pt": str(last), "last_pt_sha256": sha256(last),
                "folds_csv_sha256": sha256(args.folds), "code_sha256": {p.name: sha256(p) for p in (Path(__file__), ROOT / "scripts/train_run.py", *sorted((ROOT / "src/ppv2").glob("*.py")))},
                "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__, "gpu": torch.cuda.get_device_name(0)},
                "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")}}
    (res / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", tag, {k: v for k, v in info.items() if "seconds" in k or k == "predict"})


if __name__ == "__main__":
    main()
