#!/usr/bin/env bash
#SBATCH --job-name=ppv2_followup_screen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Training screen on the hold-out split: v2, turns, turns + open Dho et al. images; 3 seeds (job 773186, --array=1-9%3).
# Task 9 reuses the hold-out checkpoint of D_26s_tile3072. Smoke test: --array=3 --time=0:30:00 --export=ALL,SMOKE=--smoke
# The runs used scripts/followup/screen_train.py before train() gained its split argument (default "holdout", same behaviour).
set -euo pipefail
source slurm/env.sh
echo "task $SLURM_ARRAY_TASK_ID on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${APPT[@]}" --nv "$SIF" python "$CODE/scripts/followup/screen_train.py" --task "$SLURM_ARRAY_TASK_ID" ${SMOKE:-} \
    --data "$DATA" --own-tiles "$POOL/tiles_L3072_T1024_O320" --turin-tiles "$POOL/turin_open_native" --turin "$TURIN/grouped_plit_subset" \
    --weights-cache "$WCACHE" --v2-checkpoint "$RUNS/D_26s_tile3072/holdout/train/weights/last.pt" \
    --out "$RUNS/followup/screen" --results "$CODE/results/followup/screen"
