import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.metrics import (Det, ap_per_class, average_precision, iou_matrix,  # noqa: E402
                          match_image, operating_point)


def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0])


def test_match_is_one_to_one_and_confidence_ordered():
    gt = np.array([[0, 0, 10, 10]], float)
    pred = np.array([[0, 0, 10, 10], [1, 0, 11, 10]], float)
    # higher-confidence duplicate wins, the other is a false positive
    assert match_image(gt, pred, np.array([0.3, 0.9]), 0.5).tolist() == [False, True]


# Ultralytics AP definition (used by Checola et al. 2024): a perfect detector scores 0.995
# (101-point grid, the envelope drops to 0 at recall 1), and the tail after the last recall
# is a straight line to (1, 0).
ULTRA_PERFECT = 0.995


def test_perfect_predictions_give_ultralytics_max():
    gts = {"a": [Det(0, 1, (0, 0, 10, 10)), Det(0, 1, (20, 20, 30, 30))], "b": []}
    preds = {"a": [Det(0, 0.9, (0, 0, 10, 10)), Det(0, 0.8, (20, 20, 30, 30))]}
    ap = ap_per_class(gts, preds, [0])[0]
    assert ap == pytest.approx(np.full(10, ULTRA_PERFECT), abs=1e-6)


def test_ap_half_recall_ultralytics_tail():
    # one of two GT found, no FP: envelope 1 up to recall 0.5, then linear to (1, 0)
    assert average_precision(np.array([True]), np.array([0.9]), 2) == pytest.approx(0.75, abs=1e-6)


def test_fp_ranked_above_tp_lowers_ap():
    hi_fp = average_precision(np.array([False, True]), np.array([0.9, 0.5]), 1)
    hi_tp = average_precision(np.array([True, False]), np.array([0.9, 0.5]), 1)
    assert hi_tp == pytest.approx(ULTRA_PERFECT, abs=1e-6)
    assert hi_fp < hi_tp


def test_wrong_class_is_fp_and_fn():
    gts = {"a": [Det(0, 1, (0, 0, 10, 10))], "e": []}
    preds = {"a": [Det(1, 0.9, (0, 0, 10, 10))], "e": [Det(0, 0.9, (0, 0, 5, 5))]}
    st = operating_point(gts, preds, 0, 0.5)
    assert (st["TP"], st["FP"], st["FN"]) == (0, 1, 1)
    assert st["FP_per_empty_image"] == 1.0
    oi = operating_point(gts, preds, 1, 0.5)
    assert (oi["TP"], oi["FP"], oi["FN"]) == (0, 1, 0)
