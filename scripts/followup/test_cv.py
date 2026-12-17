"""Cross-validation: task table, fold check, decision rule."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_tasks_cover_every_run_once():
    cv = pytest.importorskip("cv_train")
    assert sorted(cv.TASKS) == list(range(1, 31)) and len(set(cv.TASKS.values())) == 30
    assert {(r, s) for r, s, _ in cv.TASKS.values()} == {("turns", 42), ("turns", 43), ("v2", 43)}  # v2 seed 42 exists


def test_predictions_must_match_their_fold(tmp_path):
    cs = pytest.importorskip("cv_score")
    fold_of = {f"{k}.jpg": str(k) for k in range(1, 11)}
    for k in range(1, 11):
        (tmp_path / f"f{k}").mkdir()
        (tmp_path / f"f{k}/predictions.json").write_text(json.dumps({f"{k}.jpg": [[0, 0.9, 0, 0, 1, 1]]}))
    assert len(cs.out_of_fold(tmp_path, fold_of)) == 10
    (tmp_path / "f3/predictions.json").write_text(json.dumps({"4.jpg": []}))  # an image of another fold
    with pytest.raises(ValueError):
        cs.out_of_fold(tmp_path, fold_of)


def test_decision_rule():
    cs = pytest.importorskip("cv_score")
    old, ones = np.array([[0.20, 0.24], [0.22, 0.22]]), np.ones((2, 2))
    same = {"v2": ones, "turns": ones}

    def ok(change=(-0.2, -0.3, -0.1), sparse=-0.1, new=old - 0.05, false=same, f1=same):
        return all(cs.rule(list(change), sparse, {"v2": old, "turns": new}, false, f1).values())

    assert ok()
    assert not ok(change=(-0.1, -0.25, 0.01))  # unresolved is not a gain
    assert not ok(sparse=0.01)  # gain only on the very dense traps
    assert not ok(new=old + np.array([0.02, -0.1]))  # ST more than 5% worse
    assert not ok(new=np.array([[0.1, 0.1], [0.3, 0.2]]))  # one seed above v2
    assert not ok(false={"v2": ones, "turns": ones + 0.1})
    assert not ok(f1={"v2": ones, "turns": ones - 0.02})


def test_thresholds_come_from_the_other_folds():
    cs = pytest.importorskip("cv_score")
    box, other = (0.0, 0.0, 10.0, 10.0), (50.0, 50.0, 60.0, 60.0)
    fold_of = {f"{k}.jpg": str(k) for k in range(1, 11)}
    gt = {n: [cs.Det(0, 1.0, box), cs.Det(1, 1.0, box)] for n in fold_of}
    preds = {n: [cs.Det(0, 0.9, box), cs.Det(1, 0.5, box)] for n in fold_of}
    preds["1.jpg"].append(cs.Det(0, 0.4, other))  # one false detection, in fold 1
    thr = cs.own_thresholds(preds, gt, fold_of)
    assert thr["1"][0] == 0.05 and all(thr[str(k)][0] == 0.45 for k in range(2, 11))  # fold 1 cannot learn from its own false detection
    kept = cs.cut(preds, thr, fold_of)
    assert len(kept["1.jpg"]) == 3 and len(kept["2.jpg"]) == 2
