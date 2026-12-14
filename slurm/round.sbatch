#!/usr/bin/env bash
#SBATCH --job-name=ppv2_cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# One (candidate, split) training + test prediction per array task.
# Round 1: --array=1-20%2 --cpus-per-task=2 --export=ALL,TASKS=configs/round1_tasks.tsv (job 768292)
# Round 2: --array=1-32%2 --dependency=afterany:768292 --export=ALL,TASKS=configs/round2_tasks.tsv (job 768856; F tasks 26-32 cancelled)
# Round 2b: --array=1-11%2 --dependency=afterany:768856 --export=ALL,TASKS=configs/round2b_tasks.tsv (G = F with fp32 teacher)
# Production: --array=1-1 --export=ALL,TASKS=configs/production_tasks.tsv (D, the round 2b winner, on all 615 images)
# 2 CPUs / 24G: measured on round 1 (CPU efficiency 77-91%, peak RSS 11.3 GB); the only free L40 slot had 2 CPUs.
set -euo pipefail
source slurm/env.sh
TASKS=${TASKS:?set TASKS=<tsv with task, candidate, split>}
read -r _ CAND SPLIT < <(awk -F'\t' -v t="$SLURM_ARRAY_TASK_ID" '$1==t' "$TASKS")
[[ -n "${CAND:-}" ]] || { echo "no task $SLURM_ARRAY_TASK_ID in $TASKS" >&2; exit 2; }
echo "task $SLURM_ARRAY_TASK_ID: $CAND / $SPLIT on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"${APPT[@]}" --nv "$SIF" python "$CODE/scripts/train_run.py" \
    --candidate "$CAND" --split "$SPLIT" \
    --candidates "$CODE/configs/candidates.yaml" --folds "$CODE/configs/folds.csv" \
    --data "$DATA" --tiles-root "$POOL" --weights-cache "$WCACHE" --out "$RUNS"
