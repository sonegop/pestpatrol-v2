"""uv run --extra analysis --group dev pytest scripts/followup  (from the repository root)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_checks import errors_stat, paired_stat, presence_stat, trap_number  # noqa: E402

# (image, species) counts: ST and OI on four traps; the last two are empty, the last is a smart-trap frame
TRUE = np.array([[2, 0], [0, 3], [0, 0], [0, 0]])
PRED = np.array([[1, 1], [0, 3], [1, 0], [0, 0]])
ALL = np.arange(4)


def test_errors_and_paired():
    e = errors_stat(TRUE, PRED)(ALL)
    assert e["MAE ST"] == 0.5 and e["MAE OI"] == 0.25 and e["bias ST"] == 0 and e["bias OI"] == 0.25
    d = paired_stat(TRUE, PRED, np.zeros_like(TRUE))(ALL)
    assert d["MAE ST"] == 0.5 - 0.5 and d["MAE OI"] == 0.25 - 0.75


def test_presence():
    p = presence_stat(TRUE, PRED, np.array([False, False, False, True]))(ALL)
    assert p["sensitivity ST"] == 1 and p["sensitivity OI"] == 1
    assert p["specificity ST"] == 2 / 3 and p["specificity OI"] == 2 / 3
    assert p["empty traps with any detection"] == 0.5 and p["same, smart-trap frames left out"] == 1


def test_trap_number():
    assert trap_number("A81_7cm-try1_260115_ABF.jpg") == "A81"
    assert trap_number("B104_GLUT_7cm-try1_260127_AAA.jpg") == "B104"
    assert trap_number("St_x2_A1_260223_114226.png") == "A1"
    assert trap_number("Oi_x9_260115_140924.png") is None
    assert trap_number("081QE1_7cm_260127_AAA.jpg") is None
