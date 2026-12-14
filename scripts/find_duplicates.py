"""Find candidate image pairs that show the same physical trap.

Step 1: DINOv2 (ViT-S/14) global embeddings, all-pairs cosine similarity.
Step 2: for the top-K most similar pairs, geometric verification with SIFT + RANSAC
        homography inliers (same trap => many inliers on the insect/debris layout).
Writes a CSV of candidate pairs for review; the grouping decision is made in make_folds.py
from the pairs that pass the thresholds given there.

Run (laptop, GPU optional):
  uv run --no-project --python <venv>/bin/python python scripts/find_duplicates.py \
      --images <dir> --out outputs/duplicate_candidates.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.dataset import source_of  # noqa: E402

MODEL = "vit_small_patch14_dinov2.lvd142m"
EMB_SIZE = 518
VERIFY_SIDE = 1600


def embed(paths: list[Path], device: str) -> np.ndarray:
    import timm

    model = timm.create_model(MODEL, pretrained=True, num_classes=0).eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = np.array(cfg["mean"]), np.array(cfg["std"])
    feats = []
    with torch.no_grad():
        for p in paths:
            im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (EMB_SIZE, EMB_SIZE), interpolation=cv2.INTER_AREA) / 255.0
            x = torch.from_numpy(((im - mean) / std).transpose(2, 0, 1)).float()[None].to(device)
            f = model(x)[0].cpu().numpy()
            feats.append(f / np.linalg.norm(f))
    return np.stack(feats)


def load_gray(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    s = VERIFY_SIDE / max(im.shape)
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def ransac_inliers(kd_a, kd_b) -> int:
    (ka, da), (kb, db) = kd_a, kd_b
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return len(good)
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
    return int(mask.sum()) if mask is not None else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=600, help="pairs sent to geometric verification")
    args = ap.parse_args()

    paths = sorted(args.images.glob("*.jpg"))
    names = [p.name for p in paths]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    E = embed(paths, device)
    S = E @ E.T
    iu = np.triu_indices(len(paths), 1)
    order = np.argsort(-S[iu])[: args.top_k]
    pairs = [(int(iu[0][k]), int(iu[1][k]), float(S[iu][k])) for k in order]

    sift = cv2.SIFT_create(nfeatures=4000)
    cache: dict[int, tuple] = {}

    def kd(i: int):
        if i not in cache:
            cache[i] = sift.detectAndCompute(load_gray(paths[i]), None)
        return cache[i]

    nn_sim = np.sort(S - np.eye(len(S)) * 2, axis=1)[:, -1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "source_a", "source_b", "cosine", "inliers"])
        for i, j, s in pairs:
            w.writerow([names[i], names[j], source_of(names[i]), source_of(names[j]),
                        f"{s:.4f}", ransac_inliers(kd(i), kd(j))])
    print(f"nearest-neighbour cosine: median {np.median(nn_sim):.3f}, p95 {np.quantile(nn_sim, .95):.3f}; "
          f"wrote {len(pairs)} candidate pairs to {args.out}")


if __name__ == "__main__":
    main()
