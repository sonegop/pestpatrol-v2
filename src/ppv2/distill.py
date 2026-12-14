"""Dense response distillation for Ultralytics end-to-end detectors (YOLO26 family).

Teacher and student see the same batch at the same resolution and have the same strides, so
their head outputs live on the same anchor grid: no feature adapters are needed.
Per branch (one2many, one2one):
  cls: Bernoulli KL(teacher || student) per anchor and class (BCE minus teacher entropy),
       normalised by the teacher's foreground mass;
  box: 1 - IoU of the student and teacher boxes predicted at the same anchor (decoded ltrb
       distances), weighted by the teacher foreground score and normalised by its sum. IoU keeps
       the term in the units of the student's own box loss, so the same gain applies (an L1 in
       grid units was ~9x the base box loss at gain hyp.box; measured 2026-12-10).
Added to the student's own detection loss with the same gains (hyp.cls, hyp.box) and the same
one2many/one2one branch weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class KDWeights:
    cls: float = 1.0
    box: float = 1.0


def decode_ltrb(boxes: torch.Tensor, reg_max: int) -> torch.Tensor:
    """(B, 4*reg_max, A) head output -> (B, A, 4) ltrb distances in grid units."""
    b, c, a = boxes.shape
    x = boxes.permute(0, 2, 1)
    if reg_max <= 1:
        return x
    proj = torch.arange(reg_max, dtype=x.dtype, device=x.device)
    return x.view(b, a, 4, reg_max).softmax(3).matmul(proj)


def ltrb_iou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """IoU of boxes given as (..., 4) ltrb distances from the same anchor point."""
    iw = (torch.minimum(a[..., 0], b[..., 0]) + torch.minimum(a[..., 2], b[..., 2])).clamp(min=0)
    ih = (torch.minimum(a[..., 1], b[..., 1]) + torch.minimum(a[..., 3], b[..., 3])).clamp(min=0)
    inter = iw * ih

    def area(d: torch.Tensor) -> torch.Tensor:
        return (d[..., 0] + d[..., 2]).clamp(min=0) * (d[..., 1] + d[..., 3]).clamp(min=0)

    return inter / (area(a) + area(b) - inter + eps)


def bernoulli_kl_with_logits(student_logits: torch.Tensor, teacher_prob: torch.Tensor) -> torch.Tensor:
    """Elementwise KL(Bern(p_t) || Bern(sigmoid(s))); 0 where the student matches the teacher."""
    bce = F.binary_cross_entropy_with_logits(student_logits, teacher_prob, reduction="none")
    p = teacher_prob.clamp(1e-6, 1 - 1e-6)
    entropy = -(p * p.log() + (1 - p) * (1 - p).log())
    return bce - entropy


def branch_kd(s: dict, t: dict, s_reg_max: int, t_reg_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(box_kd, cls_kd) for one head branch; teacher tensors must be detached."""
    t_prob = t["scores"].float().sigmoid()                      # (B, nc, A)
    w = t_prob.max(dim=1).values                                # (B, A) teacher foreground score
    norm = w.sum().clamp(min=1.0)
    cls_kd = bernoulli_kl_with_logits(s["scores"].float(), t_prob).sum() / norm
    iou = ltrb_iou(decode_ltrb(s["boxes"].float(), s_reg_max), decode_ltrb(t["boxes"].float(), t_reg_max))
    box_kd = ((1 - iou) * w).sum() / norm
    return box_kd, cls_kd


DEFAULT_KD = KDWeights()


def teacher_forward(teacher: torch.nn.Module, img: torch.Tensor) -> dict:
    """Teacher head outputs in fp32, outside the trainer's autocast. In fp16 the eval-mode
    teacher (BatchNorm on running statistics) overflowed on some augmented batches (2026-12-11:
    non-finite scores/boxes, NaN distillation loss, diverged students)."""
    with torch.no_grad(), torch.autocast(device_type=img.device.type, enabled=False):
        t = teacher(img.float())
    t = t[1] if isinstance(t, tuple) else t
    bad = [f"{br}.{k}" for br in ("one2many", "one2one") if br in t for k in ("scores", "boxes")
           if not torch.isfinite(t[br][k]).all()]
    if bad:
        raise FloatingPointError(f"teacher outputs non-finite in fp32: {bad}")
    return t


class DistillCriterion:
    """Wraps the student's E2ELoss; same call signature and `update()` as the wrapped criterion.
    The returned loss items gain two columns (kd_box, kd_cls): extend the trainer's loss_names."""

    def __init__(self, base, teacher: torch.nn.Module, s_reg_max: int, t_reg_max: int,
                 hyp, weights: KDWeights = DEFAULT_KD):
        self.base, self.teacher = base, teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.s_reg_max, self.t_reg_max = s_reg_max, t_reg_max
        self.gain_box, self.gain_cls = hyp.box * weights.box, hyp.cls * weights.cls

    def update(self) -> None:
        if hasattr(self.base, "update"):
            self.base.update()

    def __call__(self, preds, batch):
        loss, items = self.base(preds, batch)
        s = preds[1] if isinstance(preds, tuple) else preds
        t = teacher_forward(self.teacher, batch["img"])
        bs = batch["img"].shape[0]
        branch_w = {"one2many": getattr(self.base, "o2m", 1.0), "one2one": getattr(self.base, "o2o", 0.0)}
        extra = torch.zeros_like(loss)
        for name, wgt in branch_w.items():
            if wgt == 0 or name not in s:
                continue
            box_kd, cls_kd = branch_kd(s[name], t[name], self.s_reg_max, self.t_reg_max)
            extra[0] = extra[0] + wgt * self.gain_box * box_kd * bs
            extra[1] = extra[1] + wgt * self.gain_cls * cls_kd * bs
        # Log the added terms (per sample, gains applied) as extra loss columns: kd_box, kd_cls.
        return loss + extra, torch.cat([items, (extra[:2] / bs).detach()])
