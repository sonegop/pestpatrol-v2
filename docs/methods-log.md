# PEST PATROL model v2: design

> Design specification and decisions log of the analysis, kept as written while the work was done
> (December 2026). Candidate letters: A = 2024 recipe, B/C = whole-image YOLO26, D = PEST PATROL v2,
> E = YOLO26l on tiles, F/G = distilled YOLO26s, Z = previous PEST PATROL model. Paths refer to the
> internal layout (`model_v2/`); in this repository they are relative to the root.

Date: 2026-12-09. Goal: a more accurate ST/OI detector for PEST PATROL, trained only on the
original Checola et al. (2024) dataset, delivered as a distilled model for server-GPU inference.

## Data
615 images and 2,835 boxes (ST 1,329, OI 1,506; 150 empty), exactly as in Table 1 of the paper
(checked by `make_folds.py`). Source is assigned from the file name: scanned 2023 (160), scanned
March 2024 (230), lab IMG (127), lab PXL (30), field (18), smart trap (50).
Images are the "bright" variant (alpha 1.1, beta 10), cropped to the trap. Cluster copy is
byte-identical to the Dropbox copy (`configs/data_sha256.txt`).

## Baseline: deployed `Deliverable/Smarttrap/weights/best.pt`
YOLOv8m, 640 px, mosaic off, Adam, trained 2023-10-11 (an early experiment, not the paper's best
configuration). The March-2024 scans post-date it, so they are a clean test set for it:
mAP50 0.595, mAP50-95 0.340 (AP50 ST 0.73, OI 0.46). Smart-trap empty images: about 5 false ST
per image at conf 0.25.

## Experimental unit and leakage control
Unit: the trap image. Repeats of one physical trap were found with DINOv2 similarity plus SIFT
and RANSAC verification (`find_duplicates.py`). Different traps reach <= 120 inliers (printed
logo and grid), so pairs with >= 150 inliers are grouped (connected components). That gives 9
groups and 25 images in `folds.csv` (corrected 2026-12-14; first written as 8 and 24): overlapping lab photo series, and one translucent scan pair (front and
back of one trap). Front/back scan pairs are found only when features show through, so others
may remain. Smart-trap frames, which are one fixed scene, are grouped by ISO week.

## Protocol (agreed 2026-12-09)
1. **Grouped 10-fold CV** (StratifiedGroupKFold by source, seed 42) on all 615 images, for
   model choice and for comparison with the paper (YOLOv8s at 1280 px: mAP50 0.92 ± 0.02).
2. **Temporal hold-out**: train on the 385 images from 2023, test on the 230 March-2024 scans.
   This is the only clean comparison with the deployed model.
- No checkpoint selection on test images: fixed schedule, `val=False`, the last checkpoint is
  evaluated. (The paper chose the best epoch on the test fold, which is mildly optimistic.)
- Metrics, from stored predictions with one scorer for all model families (`ppv2.metrics`,
  Ultralytics AP definition, within 0.01 of the Ultralytics validator): mAP50, mAP50-95,
  per-class AP; per-class F1, count MAE and false alarms per empty trap at the confidence that
  maximises F1 on pooled out-of-fold predictions. The hold-out uses that threshold unchanged.
- Comparison: paired per-fold differences against the reproduced paper configuration (A), with
  95% t-intervals.

## Round 1: teacher search (folds 1-3 + hold-out; winners then run on all 10 folds)
| id | model | input |
|---|---|---|
| A | YOLOv8s | full image 1280 (paper reference) |
| B | YOLO26s | full image 1280 |
| C | YOLO26l | full image 1920 |
| D | YOLO26s | tiles: long side 3072, 1024 tiles, 320 overlap, plus a whole-image view |
| E | YOLO26l | tiles as D |
Rationale: at 1280 px a scanned insect is about 30 px (about 17 px on phone photos), so
resolution is the main lever (paper: 640 -> 1280 gave +0.06 mAP50-95). With tiles, scanned
insects are about 70 px.

## Round 2 (after round 1)
Best teacher(s) on all 10 folds plus the hold-out. Then the student: YOLO26s/m with knowledge
distillation from the teacher, trained with and without distillation on the same folds. The
distilled student is adopted only if it beats the plain student. Production model: the chosen
recipe trained on all 615 images, with the operating threshold from the CV out-of-fold
predictions.

## Done when
- The A reproduction lands near the paper (mAP50 about 0.9 under the stricter protocol).
- The chosen model beats A on paired CV mAP50-95, with an interval excluding 0, and beats the
  deployed model on the hold-out (mAP50, per-class F1, count MAE, false alarms on empty traps).
- The production weights ship with a manifest (code, data and weight checksums, versions) and an
  ONNX/TensorRT export that runs in the PEST PATROL app.

## Decisions log
- 2026-12-10, round 1 (job 768292). Tasks ran with 2 CPUs and 24 GB (the only free L40 slot had 2
  CPUs; loader workers are capped at the allocated CPUs). C (YOLO26l, full image 1920, batch 8)
  failed with a CUDA allocation error (out of memory on the 46 GB L40) and was dropped instead of
  rerun at batch 4: on the hold-out the tiled candidates D and E beat the full-image ones by about
  0.22 mAP50, so C is not on the path to the deliverable.
- Round 2: teacher E (YOLO26l, tiles), plain student D (YOLO26s, tiles), distilled student
  F = D + distillation from E of the same split. E, A (reference for the paired test) and D on folds
  4-10; F on the hold-out and folds 1-10 (configs/round2_tasks.tsv). F is adopted only if F − D on
  paired CV mAP50-95 has an interval above 0.
- 2026-12-10, distillation check before round 2 (teacher E/f1, untrained YOLO26s student, 32 f1
  training tiles). Box term as L1 of ltrb distances: 95% of its mass on confident teacher anchors,
  but ~9x the student's own box loss at gain hyp.box (L1 in grid units vs an IoU loss <= 1).
  Changed to 1 - IoU of the boxes at the same anchor: ~3.0 after gain vs base box ~1.5-1.7 at
  the start of training. Cls term kept (Bernoulli KL, 63-98% of its mass on background anchors =
  the teacher's background suppression; same normalisation and similar size as the base cls loss).
  Both terms are logged per epoch as train/kd_box and train/kd_cls in results.csv.
- 2026-12-11, F failed (round 2, job 768856). hold-out mAP50 0.000 and f1 0.040, while f2/f3 were
  slightly above D (mAP50-95 0.744 vs 0.734, 0.700 vs 0.692). Cause, reproduced locally in a real
  training epoch: the eval-mode teacher, run under the trainer's fp16 autocast, returns non-finite
  scores/boxes on some augmented batches (first at batch 77 of 1032) -> NaN distillation loss ->
  the run diverges (NaN epochs: hold-out 41/60, f1 16, f2 1, f3 0; no NaN in any non-KD run).
  Fix: teacher forward in fp32 outside autocast, failing fast on non-finite outputs. F's remaining
  tasks (26-32) were cancelled; the fixed recipe is candidate G (same config) on the hold-out and
  folds 1-10 (configs/round2b_tasks.tsv). F stays on record as the failed variant; the F-vs-D rule
  now applies to G vs D.
- 2026-12-14, round 2b verdict (job 770128, G on the hold-out and folds 1-10). G ran clean: 60/60
  epochs on all 11 splits, no NaN epoch, distillation terms finite and decreasing (kd_cls ~3.6 ->
  0.01-0.07), teacher checksum equal to E's last.pt of the same split, distill.py equal to commit
  c620b6f. Paired CV mAP50-95 over 10 folds: G − D +0.005 [−0.009, +0.018], E − D +0.004
  [−0.005, +0.013], D − A +0.064 [+0.045, +0.083]. The G − D interval includes 0, so by the pre-set
  rule **D (YOLO26s, tiles, no distillation) is the production recipe**. The teacher itself does not
  beat the student, so there was little for distillation to transfer at this data size. Hold-out
  (one run per model, no interval; exploratory): G mAP50 0.877 / mAP50-95 0.577 vs D 0.856 / 0.553,
  but ST false alarms per empty trap 0.71 vs 0.33 and ST count MAE 0.58 vs 0.46. Operating point for
  D from the pooled out-of-fold predictions (10 folds): ST conf 0.60 (F1 0.938), OI conf 0.55
  (F1 0.906). Done criteria met so far: A CV mAP50 0.906 ± 0.045 (paper 0.92 ± 0.02); D beats A on
  paired CV mAP50-95 and the deployed model on the hold-out (mAP50 0.856 vs 0.595; F1 ST 0.818 vs
  0.534, OI 0.800 vs 0.516; count MAE ST 0.46 vs 2.07, OI 0.67 vs 1.77; false alarms per empty trap
  ST 0.33 vs 2.33, OI 0.29 vs 0.96). Pending: production weights and export.
- 2026-12-14, production and export. D trained on all 615 images (job 771060, 60/60 epochs, no
  NaN). The DigiAgriApp server (gitlab.com/digiagriapp/digiagriapp-server, main) runs the detector
  in `src/remotesensing/functions.py::onnx_insect_prediction` with CPU onnxruntime in a
  python:3.13-slim image, so the export is fp32 ONNX for CPU; TensorRT/fp16 dropped (user decision)
  unless the server gets a GPU. Inference for the server and the local tools is one standalone module,
  `src/pestpatrol_tiled.py` (numpy, OpenCV, onnxruntime); the ONNX file carries the tile spec and the
  per-class thresholds in its metadata. Stand-in check (D hold-out model, 230 hold-out images, CPU):
  same mAP50/mAP50-95 as PyTorch to 3 decimals, 975/975 reference boxes matched at IoU >= 0.9,
  identical counts on 228/230 images (max difference 1), 1.65 s per image median on an i7-12700H.
  Delivery to DigiAgriApp: handover package (module + ONNX + README), no change to their code (user
  decision). The model now in the server (`scaphoideus_orientus_detection.onnx`, sha256 dd1c4586…, Ultralytics
  8.2.42, 2024-06-28, Giorgio's 01_crop_10folds/split_1) scores mAP50 0.985 on our hold-out; its
  10-fold split was drawn from the whole image folder, so it most likely trained on most hold-out
  scans and is not compared on it. Its `cv2.dnn.NMSBoxes` call receives x1,y1,x2,y2 instead of
  x,y,w,h (separate neighbouring insects far from the origin get merged); at its IoU 0.9 the
  as-written call scores better than a corrected one on the hold-out (OI count MAE 0.16 vs 0.45),
  because a correct NMS at 0.9 keeps duplicate boxes. Reported in the handover README.
