"""uv run --extra analysis --group dev pytest scripts/followup  (from the repository root)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from turin_test import Det, capture_day, day_bootstrap, measures, per_image  # noqa: E402

GT = {"a": [Det(0, 1, (0, 0, 10, 10)), Det(1, 1, (50, 50, 60, 60))], "b": [], "c": [Det(0, 1, (0, 0, 10, 10))]}
THR = {0: 0.6, 1: 0.55}


def test_capture_day():
    assert capture_day("St_Agr_M1_010725_260223_114226.png") == "260223"
    assert capture_day("A3_7cm-try1_260115_AAQ.jpg") == "260115"
    assert capture_day("FF_h_M3.jpg") == "FF_h_M3.jpg"
    assert capture_day("Oi_260119_160434.png") == "260119"


def test_perfect_empty_and_wrong_predictions():
    perfect = measures(per_image(GT, {k: [Det(d.cls, 0.9, d.box) for d in v] for k, v in GT.items()}, THR))
    assert perfect["MAE macro"] == 0 and perfect["F1 ST"] == perfect["F1 OI"] == 1
    nothing = measures(per_image(GT, {}, THR))
    assert nothing["MAE macro"] == nothing["zero-count MAE macro"] == 0.5 and nothing["F1 ST"] == 0
    wrong = measures(per_image(GT, {"b": [Det(0, 0.61, (0, 0, 5, 5)), Det(0, 0.59, (9, 9, 20, 20))]}, THR))
    assert wrong["false ST per empty image"] == 1 and wrong["false OI per empty image"] == 0


def test_bootstrap_resamples_days():
    x = np.array([0.0, 0.0, 1.0, 1.0])
    lo, hi = day_bootstrap(lambda i: {"m": x[i].mean()}, ["d1", "d1", "d2", "d2"])["m"]
    assert (lo, hi) == (0.0, 1.0)
