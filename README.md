# pestpatrol-v2

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25201166.svg)](https://doi.org/10.5281/zenodo.25201166)

`pestpatrol-v2` detects and counts *Scaphoideus titanus* (ST) and *Orientus ishidae* (OI), the leafhopper vectors of Flavescence dorée, on photos and scans of yellow sticky traps. It is the PEST PATROL v2 model: a YOLO26s detector run on overlapping 1024 px tiles of images resized to a 3072 px long side, trained on the public dataset of Checola et al. (2024).

**In grouped 10-fold cross-validation, PEST PATROL v2 reaches mAP50-95 0.684 (mAP50 0.959), +0.064 (approximate 95% CI +0.036 to +0.091) over the 2024 recipe re-run on the same folds. On 230 held-out trap scans it reaches mAP50 0.856, against 0.595 for the earlier model of the local PEST PATROL tools.**

These numbers come from models trained without the test images. The released weights were trained on all 615 images, so they have no independent test set.

![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)

## Installation

Inference needs only numpy, OpenCV and ONNX Runtime (no PyTorch, no Ultralytics):

```bash
git clone https://github.com/sonegop/pestpatrol-v2.git
cd pestpatrol-v2
uv sync                       # ONNX inference
uv sync --extra analysis      # + paper numbers and figure from results/
uv sync --extra app           # + browser app (app/app.py)
uv sync --extra train         # + training (the runs in results/ used container/pestpatrol_v2.def)
```

## Quick start

```python
import sys
sys.path.insert(0, "src")
import cv2
import pestpatrol_tiled as pp

session = pp.load_session("weights/pestpatrol_v2_yolo26s_tiles.onnx")
rgb = cv2.cvtColor(cv2.imread("trap.jpg"), cv2.COLOR_BGR2RGB)
dets = pp.detect(session, rgb)   # (N, 6): x1, y1, x2, y2, score, class; per-class thresholds applied
names = pp.model_info(session).names
print(pp.counts(dets, names))    # e.g. {'ST': 2, 'OI': 1}
cv2.imwrite("annotated.jpg", cv2.cvtColor(pp.draw(rgb, dets, names), cv2.COLOR_RGB2BGR))
```

The ONNX file carries the tile layout and the operating thresholds (ST 0.60, OI 0.55) in its metadata, so `detect` needs no settings. A median trap image takes 1.8 s on a laptop CPU (Intel Core i7-12700H). `onnx_insect_prediction_tiled` has the same signature as the detection function of the DigiAgriApp server (not yet tested inside it).

## Browser app

A one-page app to try the model on your own photos: upload a trap image, click **Detect**, and see the boxes with class and confidence score, the counts per species and a table of detections. Inference runs locally on the CPU with the ONNX model in `weights/`; images up to 50 megapixels (JPEG, PNG, TIFF, BMP, WEBP).

```bash
uv sync --extra app
uv run python app/app.py      # open http://127.0.0.1:5050; click the image to zoom
```

## Model

| | |
|---|---|
| Architecture | YOLO26s (Ultralytics 8.4.19), COCO-pretrained, 2 classes |
| Input | image resized to a 3072 px long side, 1024 px tiles with 320 px overlap, plus one whole-image view |
| Training data | all 615 images of the public dataset (1329 ST, 1506 OI boxes, 150 empty traps) |
| Files | `weights/last.pt` (PyTorch), `weights/pestpatrol_v2_yolo26s_tiles.onnx` (fp32, opset 22), `weights/SHA256SUMS` |

Details, metrics and limits are in [MODEL_CARD.md](MODEL_CARD.md).

## Reproducing the paper

`results/` holds the stored predictions of every evaluated model (49 runs), the summaries and the run manifests (cluster paths redacted); `results/followup/` adds the follow-up runs and the external test (see its README). With the dataset from Zenodo ([10.5281/zenodo.11441757](https://doi.org/10.5281/zenodo.11441757)) and the subset of Dho et al. ([10.5281/zenodo.20553173](https://doi.org/10.5281/zenodo.20553173)) every number, table and figure of the manuscript is regenerated without retraining:

```bash
uv sync --extra analysis
DATA=/path/to/InsectDetection/data   # images/ and labels/
TURIN=/path/to/grouped_plit_subset   # Dho et al. (2026), extracted grouped_split_subset.zip
for s in "turin_test.py score --turin $TURIN" "turin_errors.py --turin $TURIN" "screen_score.py --data $DATA --turin $TURIN" \
         "screen_checks.py --data $DATA" "cv_score.py --data $DATA" "cv_models.py --data $DATA" "rescore.py --data $DATA" \
         "mae_power.py --data $DATA" "ruler.py --data $DATA"; do uv run python scripts/followup/$s; done
uv run python scripts/paper_sensitivity.py --runs results/runs --data $DATA --folds configs/folds.csv \
    --summary results/summary/summary.json --out results/summary/sensitivity.json
uv run python scripts/followup/review_checks.py --data $DATA --turin $TURIN   # needs sensitivity.json
uv run python scripts/paper_numbers.py --summary results/summary/summary.json \
    --check results/onnx_check/check_all.json --production results/production/manifest.json \
    --holdout-run results/runs/D_26s_tile3072/holdout/manifest.json --data $DATA \
    --sensitivity results/summary/sensitivity.json --out paper
uv run python scripts/paper_figure.py --data $DATA --image 20240318_143822_0080.jpg \
    --pred results/runs/D_26s_tile3072/holdout/predictions.json --summary results/summary/summary.json \
    --sensitivity results/summary/sensitivity.json --out paper/figures/fig1.pdf
uv run python scripts/paper_figure2.py --turin $TURIN --out paper/figures/fig2.pdf
quarto render paper/pestpatrol_v2.qmd
```

The figure scripts write both a PDF (used by the PDF) and a PNG (used by the DOCX).

## Training

Training ran on SLURM with Apptainer (`container/pestpatrol_v2.def`); copy `slurm/env.sh.example` to `slurm/env.sh` and set the paths.

1. `scripts/find_duplicates.py` and `scripts/make_folds.py`: repeat images of the same trap (DINOv2, SIFT and RANSAC) and the grouped folds (`configs/folds.csv`, provided).
2. `slurm/prep.sbatch`: tests, then `scripts/build_tiles.py` cuts the tiles.
3. `slurm/round.sbatch` with a task list from `configs/`: `scripts/train_run.py` trains one candidate on one split (`configs/candidates.yaml`) and stores its predictions.
4. `scripts/summarize.py`: per-fold metrics, paired differences and operating thresholds.
5. `scripts/build_handover.py` and `scripts/check_onnx.py`: ONNX export with metadata, and agreement with PyTorch.

The decisions taken along the way, with dates, are in [docs/methods-log.md](docs/methods-log.md).

## Development

```bash
uv sync --extra analysis --extra app --group dev
uv run pytest -q    # tests/test_distill.py needs the train extra
```

## Authorship

The code was written primarily by Claude (Anthropic), which also drafted the manuscript in `paper/`; Codex (OpenAI) reviewed the manuscript and the release. The project was directed by Paolo Sonego ([ORCID 0000-0002-8576-0169](https://orcid.org/0000-0002-8576-0169), Fondazione Edmund Mach). A paper describing the methods and evaluation is in preparation. Until it appears, please cite the software:

Sonego, P. pestpatrol-v2: tiled YOLO26 detection of Flavescence dorée vectors on yellow sticky traps (version 2.1.0, 2026). Zenodo. doi:[10.5281/zenodo.25494268](https://doi.org/10.5281/zenodo.25494268).

The software and weights are archived on Zenodo: doi:[10.5281/zenodo.25201166](https://doi.org/10.5281/zenodo.25201166) (all versions); version 2.1.0 is doi:[10.5281/zenodo.25494268](https://doi.org/10.5281/zenodo.25494268), version 2.0.0 is doi:[10.5281/zenodo.25201167](https://doi.org/10.5281/zenodo.25201167).

Funded by Fondazione VRT (12th call, 2024), project PEST PATROL.

## Data and upstream work

- Checola, G., Sonego, P., Zorer, R., Mazzoni, V., Ghidoni, F., Gelmetti, A., Franceschi, P. A novel dataset and deep learning object detection benchmark for grapevine pest surveillance. *Frontiers in Plant Science* 15:1485216 (2024). [doi:10.3389/fpls.2024.1485216](https://doi.org/10.3389/fpls.2024.1485216)
- Dataset: [doi:10.5281/zenodo.11441757](https://doi.org/10.5281/zenodo.11441757) (CC BY 4.0).
- Jocher, G. et al. Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models (2026). [arXiv:2606.03748](https://arxiv.org/abs/2606.03748)

## Acknowledgements

We thank our co-authors on Checola et al. (2024), in particular Giorgio Checola, who built and annotated the dataset.

## License

This project, including the model weights, is licensed under the GNU Affero General Public License v3.0, the licence of Ultralytics YOLO used to train the model.
