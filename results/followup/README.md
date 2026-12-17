# Follow-up results (December 2026)

Stored predictions behind the expanded paper. The released model (v2) is unchanged; these runs test it on another dataset and test changes that did not replace it.
Scores are recomputed from these files by `scripts/followup/` into `results/summary/followup/`.

`turin` is the working name of the dataset of Dho et al. (2026), from the University of Turin and Scuola Superiore Sant'Anna: Zenodo
[10.5281/zenodo.20553173](https://doi.org/10.5281/zenodo.20553173), CC BY 4.0. We use its `grouped_split_subset.zip` (1,052 images: 739 train, 128 validation,
185 test; md5 `5cea60ac3007ff5a7291cb69d72b357b`, sha256 `f624a5bc52ba1002d7703770d5a1048fba258d7d947d4f222ff77f6b8a23a140`). The images are not copied here:
download the archive and pass the extracted folder (`grouped_plit_subset`, spelled like this in the archive) with `--turin`.

| Folder | What | Produced by |
|---|---|---|
| `turin/` | Frozen v2 on all 1,052 images, at the shipped size (long side 3072 px) and at native size; one run, protocol fixed before scoring | `scripts/followup/turin_test.py predict` (CPU, ONNX) |
| `screen/<recipe>_s<seed>/` | Training screen on the hold-out split: `v2`, `turns` (flips and quarter-turns), `turns_turin` (turns plus the open 867 images of Dho et al.), seeds 42-44. Predictions on the 230 March-2024 scans and on the 185 reserved images of Dho et al. | `scripts/followup/screen_train.py`, `slurm/followup_screen.sbatch` |
| `cv/<recipe>_s<seed>/f<k>/` | Grouped 10-fold CV of `turns` (seeds 42, 43) and `v2` (seed 43); v2 seed 42 is `results/runs/D_26s_tile3072` | `scripts/followup/cv_train.py`, `slurm/followup_cv.sbatch` |
| `label_review.json` | 109 labels in doubt, where the stored models disagreed with the annotation (the 107 of the main list and 2 optional ones), with the author's answer (`final`; 53 undecided). Not blinded; exploratory: scores on corrected labels are reported beside the original ones, never instead | review tool of the analysis record |

Manifests: training settings, seeds, checkpoint sha256, folds sha256, code sha256, versions (torch 2.4.1+cu124, Ultralytics 8.4.19, NVIDIA L40). Cluster paths are
replaced by `<SCRATCH>`, `<NFS>` and `<gpu-node>`. The code hashes match the scripts here, except `screen_train.py` in the screen manifests: the screen ran the version
before `train()` gained its `split` argument (default `"holdout"`, the same behaviour), added for the CV.

The protocols and decision rules were committed in the analysis record before the data they judge were seen: external test before any image was scored
(2026-12-15), screen rule (2026-12-15) and CV rule (2026-12-16) before any of their runs was submitted. `turin_errors.py`, `screen_checks.py`, `mae_power.py`, `ruler.py` and `review_checks.py` (added after the manuscript review) are
exploratory.

Scores (from the repository root; `--data` is the folder of the 615 images of Checola et al.):

```sh
uv run --extra analysis python scripts/followup/turin_test.py score --turin <grouped_plit_subset>
uv run --extra analysis python scripts/followup/turin_errors.py --turin <grouped_plit_subset>
uv run --extra analysis python scripts/followup/screen_score.py --data <data> --turin <grouped_plit_subset>
uv run --extra analysis python scripts/followup/screen_checks.py --data <data>
uv run --extra analysis python scripts/followup/cv_score.py --data <data>
uv run --extra analysis python scripts/followup/rescore.py --data <data>
uv run --extra analysis python scripts/followup/mae_power.py --data <data>
uv run --extra analysis python scripts/followup/ruler.py --data <data>
uv run --extra analysis python scripts/followup/review_checks.py --data <data> --turin <grouped_plit_subset>
```
