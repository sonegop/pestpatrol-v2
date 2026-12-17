#!/usr/bin/env bash
#SBATCH --job-name=ppv2_followup_cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Grouped 10-fold CV of turns (seeds 42, 43) and v2 (seed 43); v2 seed 42 is D_26s_tile3072 in results/runs (job 773993, --array=1-30%3).
# Smoke test: --array=1 --time=0:30:00 --export=ALL,SMOKE=--smoke
set -euo pipefail
source slurm/env.sh
echo "task $SLURM_ARRAY_TASK_ID on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${APPT[@]}" --nv "$SIF" python "$CODE/scripts/followup/cv_train.py" --task "$SLURM_ARRAY_TASK_ID" ${SMOKE:-} \
    --data "$DATA" --own-tiles "$POOL/tiles_L3072_T1024_O320" --weights-cache "$WCACHE" \
    --out "$RUNS/followup/cv" --results "$CODE/results/followup/cv"
