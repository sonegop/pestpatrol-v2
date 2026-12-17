"""Training screen: transpose, matched schedule, open-only pool, selection rule. Ultralytics parts run only in the container."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_schedule_matches_v2_steps():
    st = pytest.importorskip("screen_train")
    own, both = 4125, 4125 + 2175
    s = st.schedule(own, both)
    assert st.schedule(own, own) == {"epochs": 60, "close_mosaic": 5, "warmup_epochs": 3.0}
    assert abs(s["epochs"] * both / (60 * own) - 1) < 0.02


def test_reserved_images_cannot_enter_the_pool(tmp_path):
    st = pytest.importorskip("screen_train")
    (tmp_path / "index.csv").write_text("tile,image,n_labels\na,train/a.png,1\nb,test/b.png,0\n")
    with pytest.raises(ValueError):
        st.turin_pairs(tmp_path)


def test_transpose_moves_boxes_with_pixels():
    st = pytest.importorskip("screen_train")
    inst = pytest.importorskip("ultralytics.utils.instance").Instances
    img = np.zeros((100, 100, 3), np.uint8)
    img[10:20, 40:80] = 255  # y 10-20, x 40-80
    lab = {"img": img, "cls": np.array([[0]]), "instances": inst(np.array([[40, 10, 80, 20]], np.float32), np.zeros((0, 1000, 2), np.float32), bbox_format="xyxy", normalized=False)}
    out = st.RandomTranspose(1.0)(lab)
    out["instances"].convert_bbox("xyxy")
    assert out["instances"].bboxes.tolist() == [[10, 40, 20, 80]]
    assert (out["img"][40:80, 10:20] == 255).all() and out["img"].sum() == img.sum()


def test_training_transforms_give_all_8_orientations():
    st = pytest.importorskip("screen_train")
    augment = pytest.importorskip("ultralytics.data.augment")
    inst = pytest.importorskip("ultralytics.utils.instance").Instances
    random.seed(1)
    img = np.arange(16 * 16 * 3).reshape(16, 16, 3).astype(np.uint8)
    seen = set()
    for _ in range(300):
        lab = {"img": img.copy(), "cls": np.zeros((0, 1)), "instances": inst(np.zeros((0, 4), np.float32), np.zeros((0, 1000, 2), np.float32), bbox_format="xywh", normalized=False)}
        for t in (augment.RandomFlip(0.5, "vertical"), augment.RandomFlip(0.5, "horizontal"), st.RandomTranspose(0.5)):
            lab = t(lab)
        seen.add(lab["img"].tobytes())
    assert len(seen) == 8  # empty tiles are turned too


def test_selection_rule():
    sc = pytest.importorskip("screen_score")
    v2 = np.array([[0.5, 0.6], [0.5, 0.7], [0.4, 0.6]])
    false = {"v2": np.array([[0.3, 0.1], [0.4, 0.1], [0.3, 0.2]]), "turns": np.full((3, 2), 0.1), "turns_turin": np.full((3, 2), 0.1)}
    better, one_worse = v2 - 0.1, v2 + np.array([0.1, -0.3])
    assert sc.choose({"v2": v2, "turns": better, "turns_turin": one_worse}, false) == "turns"
    assert sc.choose({"v2": v2, "turns": v2, "turns_turin": v2}, false) is None
    assert sc.choose({"v2": v2, "turns": better, "turns_turin": better - 0.05}, {**false, "turns_turin": np.full((3, 2), 0.5)}) == "turns"
    noisy = np.array([[0.1, 0.1], [0.1, 0.1], [0.7, 0.7]])
    assert sc.choose({"v2": v2, "turns": noisy, "turns_turin": v2}, false) is None  # one seed is worse than v2
