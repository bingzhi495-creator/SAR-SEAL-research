"""Single-image inference for the native ScaleNet detector(s).

The full profile keeps the original resize, four rotations, BF16 autocast,
peak extraction, CPU NMS, and voting order. Detector inputs are shared and
the small decoded lattices are copied to the host together. No image, model
weights, or predictions are kept across calls. Other profiles change the
view distribution and must be evaluated separately.
"""
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sar_design_20261222'))
import assemble
import det_cnn_predict as baseline


PROFILES = {
    'all': (baseline.SCALES, 4),
    'dual2': (baseline.SCALES, 2),
    'dual3': ((800, 1024, 1280), 4),
    'native': ((800,), 4),
}


@lru_cache(maxsize=8)
def _offsets(device):
    # Avoid synchronous construction of two device tensors per forward.
    return torch.tensor([[0, -1, 0, 1, -1, 1, -1, 0, 1],
                         [0, -1, -1, -1, 0, 0, 1, 1, 1]], device=device).unbind()


def _lattice(cls, reg):
    """Device-returning equivalent of det_cnn_predict._candidate_lattice."""
    n, _, h, w = cls.shape
    raw = cls.float()
    obj = raw[:, 0]
    q = raw[:, 1].sigmoid()
    conf = (2 * obj).sigmoid() * q
    peaks = obj == F.max_pool2d(obj[:, None], 3, 1, 1)[:, 0]
    score, ix = conf.masked_fill(~peaks, 0).flatten(1).topk(192, dim=1)
    ax, ay = _offsets(ix.device)
    sx = (ix % w)[:, :, None] + ax
    sy = (ix // w)[:, :, None] + ay
    valid = (sx >= 0) & (sy >= 0) & (sx < w) & (sy < h)
    b = torch.arange(n, device=ix.device)[:, None, None]
    flat = b * h * w + sy.clamp(0, h - 1) * w + sx.clamp(0, w - 1)
    deltas = reg.float().permute(0, 2, 3, 1).reshape(-1, 4)[flat]
    centers = (torch.stack([sx, sy], dim=-1) + .5 + deltas[..., :2]) * baseline.S
    extent = baseline.MEAN * deltas[..., 2:].clamp(-3., 3.5).exp()
    low, high = centers - .5 * extent, centers + .5 * extent
    overlap = (torch.minimum(high, high[:, :, :1]) -
               torch.maximum(low, low[:, :, :1])).clamp_min(0).prod(-1)
    area = extent.prod(-1)
    iou = overlap / (area + area[:, :, :1] - overlap).clamp_min(1e-5)
    weights = valid * obj.flatten()[flat].sigmoid().pow(3) * q.flatten()[flat].square() * iou.square()
    weights = weights.masked_fill(iou < .45, 0)
    weights = weights / weights.sum(2, keepdim=True).clamp_min(1e-12)
    xy = (torch.cat([low, high], -1) * weights.unsqueeze(-1)).sum(dim=2)
    return torch.cat([xy, score.unsqueeze(-1)], -1)


@torch.inference_mode()
def boxes_for(detectors, gray, mode='all'):
    """Return native mask-grid [x1,y1,x2,y2,score] rows for query scoring.

    Pass one or both eval-mode detectors. A custom profile is a pair such as
    ((800, 1024), 2), where 2 means the first two right-angle rotations.
    """
    if gray.dtype != np.uint8 or gray.shape != (800, 800):
        raise ValueError('Expected a uint8 grayscale 800 x 800 image')
    if len(detectors) not in (1, 2):
        raise ValueError('Expected one or two ScaleNet detectors')
    device = next(detectors[0].parameters()).device
    if any(net.training or next(net.parameters()).device != device for net in detectors):
        raise ValueError('Expected eval-mode detectors on a single device')
    sizes, turns = PROFILES[mode] if isinstance(mode, str) else mode
    if (turns not in range(1, 5) or not sizes or len(set(sizes)) != len(sizes)
            or any(side < 64 or side % 32 for side in sizes)):
        raise ValueError('Invalid rotation count or image sizes')

    base = torch.from_numpy(np.ascontiguousarray(gray)).to(device).float()[None, None] / 255.
    blocks = []
    for side in sizes:
        image = base if side == 800 else F.interpolate(
            base, size=(side, side), mode='bilinear', align_corners=False)
        batch = torch.cat([image.rot90(k, (-2, -1)) for k in range(turns)], dim=0)
        for net in detectors:
            with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
                cls, reg, _ = net(batch)
            blocks.append(_lattice(cls, reg))

    raw = torch.stack(blocks).view(len(sizes), len(detectors), turns, 192, 5).cpu().numpy()
    if not np.isfinite(raw).all():
        raise FloatingPointError('Non-finite proposals')
    views = []
    for j in range(len(detectors)):
        rows = baseline.fuse([baseline._invert(raw[i, j, k], k, side)
                              for i, side in enumerate(sizes) for k in range(turns)])
        for row in rows:
            row[2] = min(800., row[2] + 1.)
            row[3] = min(800., row[3] + 1.)
        views.append(rows)
    return assemble.merge(views, [1.] * len(views), .02)
