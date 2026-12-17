"""Grouped 10-fold CV of the recipe chosen by the training screen: turns with seeds 42 and 43, v2 with seed 43 (v2 seed 42 was run for the paper).

  python cv_train.py --task 1..30 --data <orig data> --own-tiles <pool> --weights-cache <dir> --out <runs> --results <small outputs> [--smoke]
One recipe, seed and fold per task. Protocol and decision rule: docs/superpowers/specs/2026-12-15-v3-detector-options.md, "Cross-validation".
Training is screen_train.train, unchanged; the last checkpoint predicts the images of its test fold, which never influence training.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from screen_train import RECIPES, ROOT, V2, dets_to_json, predict_sliced, sha256, split_names, train

# fold by fold, so that an interrupted array leaves complete folds for all three
RUNS = (("turns", 42), ("turns", 43), ("v2", 43))
TASKS = {3 * (k - 1) + i + 1: (*RUNS[i], f"f{k}") for k in range(1, 11) for i in range(3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=sorted(TASKS), required=True)
    for k in ("data", "own-tiles", "weights-cache", "out", "results"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--folds", type=Path, default=ROOT / "configs/folds.csv")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    recipe, seed, split = TASKS[args.task]
    tag, sub = f"{recipe}_s{seed}/{split}", "smoke" if args.smoke else ""
    run, res = (args.out / sub / tag).resolve(), (args.results / sub / tag).resolve()
    if (res / "manifest.json").exists():  # written last
        print(f"{tag} already complete; skipping")
        return
    if run.exists():
        shutil.rmtree(run)  # an interrupted earlier attempt of this same run
    run.mkdir(parents=True)
    res.mkdir(parents=True, exist_ok=True)

    import torch
    import ultralytics
    from ultralytics import YOLO

    last, info = train(recipe, seed, run, args, split)
    test = [args.data / "images" / n for n in split_names(args.folds, split)[1]][:4 if args.smoke else None]
    (res / "predictions.json").write_text(json.dumps(dets_to_json(predict_sliced(YOLO(str(last)), test, V2))))
    code = (Path(__file__), Path(__file__).with_name("screen_train.py"), ROOT / "scripts/train_run.py", *sorted((ROOT / "src/ppv2").glob("*.py")))
    manifest = {"recipe": recipe, "seed": seed, "split": split, "settings": RECIPES[recipe], "smoke": args.smoke, "n_test_images": len(test), **info,
                "last_pt": str(last), "last_pt_sha256": sha256(last), "folds_csv_sha256": sha256(args.folds), "code_sha256": {p.name: sha256(p) for p in code},
                "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__, "gpu": torch.cuda.get_device_name(0)},
                "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURMD_NODENAME")}}
    (res / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done", tag, info["train_seconds"], "s")


if __name__ == "__main__":
    main()
