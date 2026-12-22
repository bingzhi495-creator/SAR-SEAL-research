"""Per-query mask quality before classification and top-k selection.

The head scores all queries. Only the training loss accepts assignments and
supervision. Mixing the resulting probability into the ship slot is external.
"""
import torch
from torch import nn
import torch.nn.functional as F


def _conv(cin, kernel):
    return nn.Sequential(nn.Conv2d(cin, 16, kernel, padding=kernel // 2, bias=False),
                         nn.GroupNorm(4, 16), nn.SiLU())


def _rival(boxes, score):
    """Strongest overlapping competing query. No NMS or score threshold."""
    center, wh = boxes.chunk(2, -1)
    lo, hi = center - wh / 2, center + wh / 2
    overlap = (torch.minimum(hi[:, :, None], hi[:, None]) -
               torch.maximum(lo[:, :, None], lo[:, None])).clamp_min(0).prod(-1)
    area = wh.prod(-1)
    iou = overlap / (area[:, :, None] + area[:, None] - overlap).clamp_min(1e-8)
    other = iou * score[:, None, :]
    other.diagonal(dim1=1, dim2=2).zero_()
    return other.amax(-1)


class Quality(nn.Module):
    """Soft foreground and local contrast pooled from the last spatial block."""

    def __init__(self, kind, ops):
        super().__init__()
        if kind not in ("plain", "lie", "shuffle"):
            raise ValueError(kind)
        self.kind = kind
        # Create common layers first to preserve shared initialization across arms.
        self.down = _conv(256, 1)
        self.query = nn.Sequential(nn.Linear(256, 64), nn.SiLU())
        self.read = nn.Sequential(nn.Linear(64 + 32 + 16, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.constant_(self.read[-1].bias, -2.)
        self.block = ops["ShuffleUnitV1"](16, 16) if kind == "shuffle" else _conv(16, 3)
        if kind == "lie":
            # Same fixed Gaussian LIE as network.Spatial. Its original forward
            # uses average pooling in place of the registered local_sum layer.
            self.lie = ops["gauss"](3, 3)
            self.lie.local_sum.requires_grad_(False)
            self.image = _conv(2, 3)

    def forward(self, q, x, z, boxes, logits, rgb):
        field = self.down(x)
        if self.kind == "lie":
            pair = self.lie(F.avg_pool2d(rgb, 4, 4))
            field = field + self.image(torch.cat(pair, 1))
        field = self.block(field)
        contrast = field - F.avg_pool2d(field, 5, 1, 2, count_include_pad=False)
        # Apply the same query weights to raw and high-pass channels in one
        # matrix product. Squaring suppresses diffuse low-probability background.
        evidence = torch.cat((field, contrast), 1).flatten(2).transpose(1, 2)
        p = z.sigmoid()
        weights = p.square().flatten(2)
        norm = weights.sum(-1)
        pooled = torch.bmm(weights, evidence) / norm.clamp_min(1e-6).unsqueeze(-1)

        fg = (z > 0).to(p.dtype)
        area = fg.sum((-2, -1))
        mass = p.sum((-2, -1)).clamp_min(1e-6)
        purity = (p * fg).sum((-2, -1)) / area.clamp_min(1)
        variation = p.diff(dim=-1).abs().sum((-2, -1)) + p.diff(dim=-2).abs().sum((-2, -1))
        w, h = (boxes[..., 2:] * 144).clamp_min(.1).unbind(-1)
        cls = logits[..., 0]
        prob = cls.sigmoid()
        rival = _rival(boxes, prob)
        # Fixed transforms avoid fitting batch statistics across unrelated queries.
        stats = torch.stack((
            cls / 4, prob, rival, prob - rival,
            w.log() / 2, h.log() / 2, (w / h).log() / 2, area / (area + w * h),
            area.log1p() / 4, mass.log1p() / 4, z.amax((-2, -1)) / 4,
            purity, norm / mass, variation / mass, area / mass,
            (mass.log1p() - area.log1p()) / 2,
        ), -1).clamp(-5, 5)
        return self.read(torch.cat((self.query(q), pooled, stats), -1)).squeeze(-1)


@torch.no_grad()
def _supervision(z, logits, ids, gt):
    """Use the GT-ordered Hungarian assignment, not best-over-GT duplicates."""
    if z.shape[0] != 1 or ids.shape != (1, len(gt)) or gt.shape[1:] != (1, 800, 800):
        raise ValueError("Expected one image and one query ID per 800x800 GT mask")
    target = torch.zeros_like(logits[..., 0])
    weight = .01 + .99 * logits[..., 0].sigmoid()
    if len(gt):
        selected = z[0].index_select(0, ids[0])
        pred = F.interpolate(selected[:, None], (800, 800), mode="bilinear",
                             align_corners=False) > 0
        truth = gt > .5
        inter = (pred & truth).sum((1, 2, 3), dtype=torch.int32)
        union = (pred | truth).sum((1, 2, 3), dtype=torch.int32).clamp_min(1)
        # Exact tests at IoU k/20 for k=10..19, including the threshold.
        levels = torch.arange(10, 20, device=z.device, dtype=torch.int32)
        hits = (20 * inter[:, None] >= levels * union[:, None]).float().mean(-1)
        target[0, ids[0]] = hits.to(target.dtype)
        weight[0, ids[0]] = 1.
    return target, weight


def quality_loss(quality_logits, z, logits, ids, gt):
    """Per-image weighted BCE. Unmatched queries remain negative at every score."""
    target, weight = _supervision(z, logits, ids, gt)
    ce = F.binary_cross_entropy_with_logits(quality_logits, target, reduction="none")
    return (weight * ce).sum() / weight.sum()
