# Model card: PEST PATROL v2

## Model details
- Detector of *Scaphoideus titanus* (ST, class 0) and *Orientus ishidae* (OI, class 1) on yellow sticky traps.
- YOLO26s (Ultralytics 8.4.19), COCO-pretrained, fine-tuned for 60 epochs (batch 16, seed 42) on tiles: image resized to a 3072 px long side, 1024 px tiles with 320 px overlap, plus one whole-image view per image; 6195 training samples; 1.7 h on one NVIDIA L40.
- Released as PyTorch (`last.pt`) and ONNX (fp32, opset 22, tile layout and thresholds in the metadata). Inference: `src/pestpatrol_tiled.py`.
- Version 2.0.0, December 2026. Author: Paolo Sonego (Fondazione Edmund Mach). Licence: AGPL-3.0.

## Intended use
Counting the two Flavescence dorée vectors on yellow sticky trap images (scans and photos) to support vector monitoring in vineyards, with a person checking the detections. Not intended as the only basis for phytosanitary decisions.

## Training data
All 615 images of the public dataset of Checola et al. (2024), doi:10.5281/zenodo.11441757: field photos, laboratory photos, scans and smart-trap frames from Trentino (northern Italy), 2023 season, one trap brand; 1329 ST and 1506 OI boxes, 150 traps without insects.

## Evaluation
Protocol fixed before training: grouped 10-fold cross-validation (repeat images of a trap in one fold, no checkpoint chosen on test images) and a later-scan hold-out (trained on the 385 images from 2023, tested on the 230 scans from March 2024). These accuracy estimates come from separately trained evaluation models. The released weights were trained on all 615 images and have no independent test set.

| Setting | mAP50 | mAP50-95 | F1 ST / OI | Mean absolute count error ST / OI | False detections per empty trap ST / OI |
|---|---|---|---|---|---|
| Cross-validation (out-of-fold) | 0.959 ± 0.019 | 0.684 ± 0.029 | 0.938 / 0.906 | 0.20 / 0.24 | 0.07 / 0.03 |
| Later-scan hold-out | 0.856 | 0.553 | 0.818 / 0.800 | 0.46 / 0.67 | 0.33 / 0.29 |

Cross-validation mAP is mean ± SD over folds. F1, count error and false detections use the operating thresholds (ST 0.60, OI 0.55), chosen to maximize F1 on pooled out-of-fold predictions; out-of-fold values are therefore optimistic. The hold-out uses the same thresholds, which were chosen on cross-validation predictions that included the hold-out scans; this affects F1, count error and false detections, not mAP. Against the 2024 recipe on the same folds: mAP50-95 +0.064 (95% CI +0.036 to +0.091) (Nadeau–Bengio corrected, approximate). ONNX and PyTorch gave the same per-class counts on 615 of 615 images.

## Limitations
- One trap brand, one region and one season; accuracy on other traps, cameras or regions is untested.
- The hold-out contains scans only; agreement with entomologists' counts on new field traps is untested.
- Weakest points on the hold-out: OI (F1 0.800) and false ST detections on empty traps (0.33 per trap).
- Each configuration was trained once per fold, so variation across training seeds is not quantified.

## Acknowledgements

We thank our co-authors on Checola et al. (2024), in particular Giorgio Checola, who built and annotated the dataset.

## Citation
See [README.md](README.md#authorship) and [CITATION.cff](CITATION.cff).
