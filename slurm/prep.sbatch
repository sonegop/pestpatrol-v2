#!/usr/bin/env bash
#SBATCH --job-name=ppv2_prep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# One-off preparation: unit tests in the container, tile pool, pretrained weights, image checksum.
set -euo pipefail
source slurm/env.sh
mkdir -p "$POOL" "$RUNS" "$WCACHE"

# the image has no pytest: install it into a scratch target dir for the test step only
PYTEST_LIB=$SCRATCH/cache/pylib/pytest-8.4.2
[[ -d $PYTEST_LIB ]] || "${APPT[@]}" "$SIF" python -m pip install -q --no-cache-dir --target "$PYTEST_LIB" pytest==8.4.2
"${APPT[@]}" --env PYTHONPATH=$PYTEST_LIB:$CODE/src "$SIF" python -m pytest -q -p no:cacheprovider "$CODE/tests"
"${APPT[@]}" "$SIF" python "$CODE/scripts/build_tiles.py" --data "$DATA" \
    --out "$POOL/tiles_L3072_T1024_O320" --long-side 3072 --tile 1024 --overlap 320
cd "$WCACHE"
"${APPT[@]}" "$SIF" python -c "
from ultralytics.utils.downloads import attempt_download_asset as d
for n in ['yolov8s.pt','yolo26n.pt','yolo26s.pt','yolo26m.pt','yolo26l.pt','yolo26x.pt']: print(d(n))"
sha256sum yolov8s.pt yolo26*.pt > weights_sha256.txt
sha256sum "$SIF" > "$POOL/sif_sha256.txt"
cat weights_sha256.txt "$POOL/sif_sha256.txt"
