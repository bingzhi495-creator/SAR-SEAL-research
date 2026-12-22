"""Single-site adapters for RF-DETR Seg Nano, without changes to its head.

Each forward takes post-block spatial features x, projected mask queries q,
normalized cxcywh boxes in q order and unnormalized RGB in [0,1]. The output
is a replacement x, except for GeoKernel which returns an additive mask logit.

CAA, OAEM and NDM call the project's PyTorch reimplementations directly.
GeoStack uses the existing module in a bottleneck. Other branches are
adaptations, not reproductions of thesis results or complete external models.
All use a single zero gate or a zero-initialized readout, never both.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from carrier.caa_op import CAA
from carrier.geostack_op import GeoStack
from carrier.ndm_op import NDM
from carrier.oaem_op import OAEM


class FeatureOnly(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x, q, boxes, rgb):
        return self.op(x)


def zero_readout(d, c, groups=1):
    layer = nn.Conv2d(d, c, 1, groups=groups, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def compress(c, d):
    return nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.GroupNorm(4, d), nn.SiLU())


def shuffle2(x):
    # torch.channel_shuffle lacks a backward implementation on some runtimes.
    b, c, h, w = x.shape
    return x.reshape(b, 2, c // 2, h, w).transpose(1, 2).reshape_as(x)


class GeoStackBottle(nn.Module):
    """carrier/geostack_op.py at 32 channels, k=3. Its own gate starts at 0."""
    def __init__(self, c, d=32):
        super().__init__()
        self.down = compress(c, d)
        self.stack = GeoStack(d, k=3)
        self.up = nn.Conv2d(d, c, 1, bias=False)

    def forward(self, x, q, boxes, rgb):
        z = self.down(x)
        return x + self.up(self.stack(z) - z)


class Strip(nn.Module):
    """carrier/strip_addon.py parallel k=7. GN replaces BN for single images.

    Keep only the zero expansion so its weights receive gradients at step 1.
    The historical simultaneous zero gamma and zero projection would stall.
    """
    def __init__(self, c):
        super().__init__()
        d = c // 4
        self.reduce = nn.Conv2d(c, d, 1, bias=False)
        self.h = nn.Conv2d(d, d, (1, 7), padding=(0, 3), groups=d, bias=False)
        self.v = nn.Conv2d(d, d, (7, 1), padding=(3, 0), groups=d, bias=False)
        self.norm = nn.GroupNorm(8, d)
        self.up = zero_readout(d, c)

    def forward(self, x, q, boxes, rgb):
        z = self.reduce(x)
        return x + self.up(F.relu(self.norm(self.h(z) + self.v(z))))


class SFEM(nn.Module):
    """Thesis §4.3.2 and UNet++/KD/new_student_model.py shuffle pattern.

    Stride-one split/skip, depthwise, grouped pointwise and shuffle. The
    additional grouped residual readout keeps the existing 256 channels.
    This is an add-on and cannot establish savings from block replacement.
    """
    def __init__(self, c):
        super().__init__()
        d = c // 2
        self.path = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=1, groups=d, bias=False),
            nn.Conv2d(d, d, 1, groups=4, bias=False),
            nn.GroupNorm(8, d), nn.ReLU())
        self.up = zero_readout(c, c, groups=8)

    def forward(self, x, q, boxes, rgb):
        a, b = x.chunk(2, dim=1)
        return x + self.up(shuffle2(torch.cat((a, self.path(b)), 1)))


class IntensityXY(nn.Module):
    """LIE adaptation from thesis §3.2.2, equations 3-1 through 3-9.

    Use image-normalized SAR display intensity, not physical backscatter.
    Apply learned sigmoid and fixed Gaussian at RGB resolution, then pool
    to the feature grid before local sum, pointwise MLP and axial filters.
    """
    def __init__(self):
        super().__init__()
        g = torch.exp(-0.5 * torch.arange(-2, 3).float().square())
        g = g / g.sum()
        self.register_buffer("kernel", torch.outer(g, g)[None, None])
        self.log_slope = nn.Parameter(torch.tensor(0.5))
        self.threshold = nn.Parameter(torch.tensor(1.0))
        self.mlp = nn.Sequential(nn.Conv2d(1, 8, 1), nn.SiLU(), nn.Conv2d(8, 3, 1))
        self.h = nn.Conv2d(4, 1, (1, 5), padding=(0, 2), bias=False)
        self.v = nn.Conv2d(4, 1, (5, 1), padding=(2, 0), bias=False)

    def forward(self, rgb, hw):
        gray = rgb.mean(1, keepdim=True)
        var, mean = torch.var_mean(gray, dim=(-2, -1), unbiased=False, keepdim=True)
        z = (gray - mean) * (var + 1e-5).rsqrt()
        response = torch.sigmoid(self.log_slope.exp() * (z - self.threshold))
        y = F.adaptive_avg_pool2d(F.conv2d(response, self.kernel, padding=2), hw)
        local = F.avg_pool2d(y, 3, stride=1, padding=1, divisor_override=1)
        w = torch.sigmoid(torch.cat((local, self.mlp(y)), 1))
        return torch.cat((self.h(w), self.v(w)), 1)


class LIE(nn.Module):
    """Test the two intensity channels alone with a pointwise residual."""
    def __init__(self, c):
        super().__init__()
        self.xy = IntensityXY()
        self.up = zero_readout(2, c)

    def forward(self, x, q, boxes, rgb):
        return x + self.up(self.xy(rgb, x.shape[-2:]))


class TEM(nn.Module):
    """Thesis §3.2.3. Replace random full-grid MHSA with fixed 12x12 tokens.

    Keep two spatial axes at feature resolution, learned max/average fusion,
    channel shuffle and local/global concatenation. No stochastic branches.
    """
    def __init__(self, c, d=32):
        super().__init__()
        self.down = compress(c, d)
        self.xy = IntensityXY()
        self.weights = nn.Parameter(torch.zeros(2))
        self.attn = nn.MultiheadAttention(d, 4, dropout=0.0, batch_first=True)
        self.up = zero_readout(2 * d, c)

    def forward(self, x, q, boxes, rgb):
        b, _, h, w = x.shape
        z = self.down(x)
        a, r = self.weights.softmax(0).unbind()
        z = a * F.max_pool2d(z, 3, 1, 1) + r * F.avg_pool2d(z, 3, 1, 1)
        xy = self.xy(rgb, (h, w))
        fused = (z.reshape(b, 2, -1, h, w) * xy[:, :, None]).flatten(1, 2)
        local = shuffle2(fused)
        seq = F.adaptive_avg_pool2d(local, (12, 12)).flatten(2).transpose(1, 2)
        ctx = self.attn(seq, seq, seq, need_weights=False)[0]
        ctx = ctx.transpose(1, 2).reshape(b, -1, 12, 12)
        ctx = F.interpolate(ctx, (h, w), mode="bilinear", align_corners=False)
        return x + self.up(torch.cat((local, ctx), 1))


class PSConv(nn.Module):
    """Shape sampling adaptation, thesis §3.2.4 and carrier/dsconv_teacher.py.

    Two orthogonal five-tap paths use cumulative transverse offsets. The
    center stays fixed, so only four offsets per axis are learned. Vectorized
    grid sampling and depthwise tap weights replace historical DSConv's
    interpolation and dense projection. Inject the LIE maps after spatial
    attention. No encoder stage, change of resolution or mmdet dependency.
    """
    def __init__(self, c, d=32):
        super().__init__()
        self.down = compress(c, d)
        self.xy = IntensityXY()
        self.offset = nn.Conv2d(d, 8, 3, padding=1)
        self.taps = nn.Parameter(torch.randn(1, d, 5, 1, 1) * 0.2)
        self.attn = nn.Conv2d(2, 1, 7, padding=3)
        self.mix = nn.Parameter(torch.ones(1, 2, 1, 1, 1))
        self.up = zero_readout(d, c)

    def forward(self, x, q, boxes, rgb):
        z = self.down(x)
        b, d, h, w = z.shape
        offsets = self.offset(z).tanh().reshape(b, 2, 4, h, w)
        left, right = offsets.chunk(2, dim=2)
        shift = torch.cat((left.flip(2).cumsum(2).flip(2), torch.zeros_like(left[:, :, :1]),
                           right.cumsum(2)), 2)
        def center(n):
            return (torch.arange(n, device=z.device, dtype=z.dtype) + 0.5) * (2 / n) - 1
        xx = center(w)[None, None, None, :]
        yy = center(h)[None, None, :, None]
        step = torch.arange(-2, 3, device=z.device, dtype=z.dtype)[None, :, None, None]
        grid_x = torch.stack(((xx + step * (2 / w)).expand(b, 5, h, w),
                              yy + shift[:, 0] * (2 / h)), -1)
        grid_y = torch.stack((xx + shift[:, 1] * (2 / w),
                              (yy + step * (2 / h)).expand(b, 5, h, w)), -1)
        grid = torch.cat((grid_x, grid_y), 0).reshape(2 * b, 5 * h, w, 2)
        # Keep each spatial axis paired with its own half of the channels.
        planes = torch.cat(z.chunk(2, dim=1), 0)
        v = F.grid_sample(planes, grid, align_corners=False, padding_mode="border")
        v = torch.cat(v.chunk(2, dim=0), 1).reshape(b, d, 5, h, w)
        v = (v * self.taps).sum(2)
        stats = torch.cat((v.mean(1, keepdim=True), v.amax(1, keepdim=True)), 1)
        v = v * self.attn(stats).sigmoid()
        v = v.reshape(b, 2, -1, h, w) + self.mix * self.xy(rgb, (h, w))[:, :, None]
        return x + self.up(v.flatten(1, 2))


class GeoKernel(nn.Module):
    """Query-conditioned elliptical logit, adapted from geokernel_m2f_head.py.

    Use frozen cxcywh box anchors and cell centers instead of absolute center
    prediction. A projected query predicts residual center, orientation, axis
    lengths, amplitude and slope. A signed zero gate replaces the historical
    sigmoid gate so the initial additive logit is exactly zero.
    """
    is_logit = True

    def __init__(self, c):
        super().__init__()
        self.geom = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 64), nn.SiLU(), nn.Linear(64, 8))
        nn.init.zeros_(self.geom[-1].weight)
        nn.init.zeros_(self.geom[-1].bias)

    def forward(self, x, q, boxes, rgb):
        h, w = x.shape[-2:]
        tx, ty, sin, dcos, da, db, gate, slope = self.geom(q).float().unbind(-1)
        cos = 1 + dcos
        norm = (sin.square() + cos.square() + 1e-6).rsqrt()
        sin, cos = sin * norm, cos * norm
        cx, cy, width, height = boxes.float().unbind(-1)
        a = (width * w * 0.5 * da.tanh().exp()).clamp_min(0.5)
        b = (height * h * 0.5 * db.tanh().exp()).clamp_min(0.5)
        cx = (cx + 0.25 * width * tx.tanh()) * w
        cy = (cy + 0.25 * height * ty.tanh()) * h
        dx = torch.arange(w, device=x.device).float() + 0.5 - cx[..., None, None]
        dy = (torch.arange(h, device=x.device).float() + 0.5)[:, None] - cy[..., None, None]
        sin, cos = sin[..., None, None], cos[..., None, None]
        r2 = ((dx*cos + dy*sin) / a[..., None, None]).square()
        r2 = r2 + ((dy*cos - dx*sin) / b[..., None, None]).square()
        prior = ((1 + F.softplus(slope))[..., None, None] * (1 - r2)).clamp(-20, 20)
        return (gate.tanh()[..., None, None] * prior).to(x.dtype)


_BUILD = dict(psconv=PSConv, tem=TEM, lie=LIE, sfem=SFEM, geokernel=GeoKernel,
              strip=Strip, oaem=lambda c: FeatureOnly(OAEM(c)), caa=lambda c: FeatureOnly(CAA(c)),
              ndm=lambda c: FeatureOnly(NDM(c)), geostack=GeoStackBottle)
NAMES = list(_BUILD)


def build(name, head):
    """Construct an independent CPU branch without retaining or mutating head."""
    c = head.spatial_features_proj.in_channels
    if c != 256:
        raise ValueError("Expected the 256-channel RF-DETR mask feature")
    return _BUILD[name](c)
