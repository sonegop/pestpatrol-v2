#!/usr/bin/env bash
#SBATCH --job-name=ppv2_followup_prep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Follow-up, preparation: the subset of Dho et al. (2026) from Zenodo (md5 checked), unit tests, tile pool of its open part (train + validation).
# The runs in results/followup used the same steps from the analysis record; only the paths were adapted. Needs TURIN in slurm/env.sh.
set -euo pipefail
source slurm/env.sh
mkdir -p "$TURIN"
cd "$TURIN"
if [[ ! -d grouped_plit_subset ]]; then  # the folder inside the archive is spelled like this
  check() { echo "5cea60ac3007ff5a7291cb69d72b357b  grouped_split_subset.zip" | md5sum -c -; }
  # Zenodo may close the connection early: resume the partial file, then the checksum must match
  check || for _ in 1 2 3 4 5; do
    curl -fsSL -C - -o grouped_split_subset.zip "https://zenodo.org/records/20553173/files/grouped_split_subset.zip?download=1" && break || sleep 20
  done
  check
  "${APPT[@]}" "$SIF" python -I -m zipfile -e grouped_split_subset.zip "$TURIN"
fi
cd "$CODE"
"${APPT[@]}" "$SIF" python -m pytest -q -p no:cacheprovider scripts/followup/test_screen.py
"${APPT[@]}" "$SIF" python scripts/followup/screen_data.py --turin "$TURIN/grouped_plit_subset" --out "$POOL/turin_open_native"
