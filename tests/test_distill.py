import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppv2.distill import bernoulli_kl_with_logits, branch_kd, decode_ltrb, ltrb_iou  # noqa: E402


def _branch(scores, boxes):
    return {"scores": scores, "boxes": boxes}


def test_kl_is_zero_when_student_matches_teacher():
    logits = torch.randn(2, 2, 50)
    kl = bernoulli_kl_with_logits(logits, logits.sigmoid())
    assert kl.abs().max() < 1e-4


def test_kd_zero_for_identical_outputs_and_positive_otherwise():
    torch.manual_seed(0)
    sc, bx = torch.randn(2, 2, 30), torch.rand(2, 4, 30) * 5
    box0, cls0 = branch_kd(_branch(sc, bx), _branch(sc, bx), 1, 1)
    assert box0.abs() < 1e-6 and cls0.abs() < 1e-4
    box1, cls1 = branch_kd(_branch(sc + 1.0, bx + 0.5), _branch(sc, bx), 1, 1)
    assert box1 > 0 and cls1 > 0


def test_gradient_reaches_student_only():
    s_sc = torch.randn(1, 2, 10, requires_grad=True)
    s_bx = torch.rand(1, 4, 10, requires_grad=True)
    t_sc, t_bx = torch.randn(1, 2, 10), torch.rand(1, 4, 10)
    box, cls = branch_kd(_branch(s_sc, s_bx), _branch(t_sc, t_bx), 1, 1)
    (box + cls).backward()
    assert s_sc.grad is not None and s_bx.grad is not None and s_sc.grad.abs().sum() > 0


def test_decode_dfl_expectation():
    reg_max = 4
    logits = torch.full((1, 4 * reg_max, 1), -1e4)
    logits[0, [2, 4 + 1, 8 + 3, 12 + 0], 0] = 0.0   # one-hot bins 2, 1, 3, 0
    assert decode_ltrb(logits, reg_max)[0, 0].tolist() == [2.0, 1.0, 3.0, 0.0]


def test_criterion_adds_kd_and_logs_it_as_two_extra_items():
    from types import SimpleNamespace

    from ppv2.distill import DistillCriterion

    torch.manual_seed(0)
    bs, nc, a = 2, 2, 5
    base_items = torch.tensor([0.4, 2.0, 0.1])

    def head(scale):
        return {"scores": torch.randn(bs, nc, a) * scale, "boxes": torch.rand(bs, 4, a) * 3}

    class Base:  # stands in for Ultralytics' E2ELoss
        o2m, o2o = 0.8, 0.2

        def __call__(self, preds, batch):
            return base_items * bs, base_items

    class Teacher(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, img):
            return self.out

    crit = DistillCriterion(Base(), Teacher({"one2many": head(3.0), "one2one": head(3.0)}), 1, 1,
                            SimpleNamespace(box=7.5, cls=0.5))
    loss, items = crit({"one2many": head(1.0), "one2one": head(1.0)}, {"img": torch.zeros(bs, 3, 8, 8)})
    assert items.shape == (5,)
    assert torch.equal(items[:3], base_items)
    added = (loss - base_items * bs)[:2] / bs
    assert torch.allclose(items[3:], added) and (added > 0).all()
    assert loss[2] == base_items[2] * bs  # dfl untouched


def test_ltrb_iou_known_values():
    a = torch.tensor([1.0, 1.0, 1.0, 1.0])          # 2x2 box around the anchor
    assert torch.isclose(ltrb_iou(a, a), torch.tensor(1.0))
    assert torch.isclose(ltrb_iou(a, 2 * a), torch.tensor(0.25))  # 4 / 16
    shifted = torch.tensor([0.0, 1.0, 2.0, 1.0])    # same size, moved right by 1
    assert torch.isclose(ltrb_iou(a, shifted), torch.tensor(2 / 6))
    assert ltrb_iou(a, torch.tensor([-1.0, 1.0, 1.0, 1.0])) == 0  # degenerate box


def test_teacher_runs_in_fp32_outside_autocast():
    from ppv2.distill import teacher_forward

    seen = {}

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(12, 4))

        def forward(self, img):
            y = img.flatten(1) @ self.w  # bf16 under CPU autocast, fp32 without it
            seen["dtype"] = y.dtype
            return {"one2many": {"scores": y, "boxes": y}}

    img = torch.rand(2, 3, 2, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        teacher_forward(Teacher(), img.half())
    assert seen["dtype"] == torch.float32


def test_teacher_nonfinite_output_fails_fast():
    import pytest

    from ppv2.distill import teacher_forward

    class Teacher(torch.nn.Module):
        def forward(self, img):
            return {"one2many": {"scores": torch.tensor([float("inf")]), "boxes": torch.zeros(1)}}

    with pytest.raises(FloatingPointError, match="one2many.scores"):
        teacher_forward(Teacher(), torch.zeros(1, 3, 2, 2))
