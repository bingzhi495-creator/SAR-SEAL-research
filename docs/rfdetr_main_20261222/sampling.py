"""Local corrections to RF-DETR's single-level deformable attention."""
import torch
from torch import nn
import torch.nn.functional as F


class Sampling(nn.Module):
    """Predict additive residuals for sampling_offsets and attention_weights.

    Each call sees one image and one decoder layer. The two returned tensors
    follow the unreshaped Linear outputs, before coordinate scaling or softmax.
    """

    def __init__(self, kind, ops, heads, points):
        super().__init__()
        # network also constructs Sampling in its arm factory.
        if __package__:
            from .network import Spatial, zero
        else:
            from network import Spatial, zero

        if kind not in ('plain', 'lie', 'ps', 'shuffle') or min(heads, points) < 1:
            raise ValueError((kind, heads, points))
        self.kind, self.heads, self.points = kind, heads, points
        self.query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(32 + 5 * 16 + 2, 64), nn.SiLU())
        self.offset = zero(nn.Linear(64, heads * points * 2, bias=False))
        self.weight = zero(nn.Linear(64, heads * points, bias=False))

        # Share Spatial's construction, keeping its 16-channel features before
        # the zero readout. Two consecutive zero projections would stall learning.
        spatial = Spatial(256, 'conv' if kind == 'plain' else kind, ops)
        self.down, self.block = spatial.down, spatial.block
        if kind in ('lie', 'ps'):
            self.lie, self.img = spatial.lie, spatial.img
            # The original LIEModule uses avg_pool2d in place of this parameter.
            self.lie.local_sum.requires_grad_(False)
        if kind == 'ps':
            self.axes = spatial.axes
            # Each legacy DSConv registers both kernels but uses only its own axis.
            self.axes[0].dsc_conv_y.requires_grad_(False)
            self.axes[1].dsc_conv_x.requires_grad_(False)
        self.register_buffer('grid', torch.tensor(
            [(x, y) for y in (-1., 0., 1.) for x in (-1., 0., 1.)]))

    def _field(self, memory, rgb):
        x = self.down(memory.transpose(1, 2).reshape(1, 256, 48, 48))
        if self.kind in ('lie', 'ps'):
            # Extract directional evidence before averaging onto the P4 lattice.
            pair = torch.cat(self.lie(F.interpolate(rgb, (144, 144), mode='area')), 1)
            xy = self.img(F.avg_pool2d(pair, 3, 3))
            x = x + xy
        z = self.block(x)
        if self.kind == 'ps':
            axes = [op(x) * (1 + .5 * gate.tanh())
                    for op, gate in zip(self.axes, xy.chunk(2, 1))]
            z = z + torch.cat(axes, 1)
        return z

    def forward(self, query, reference_points, memory, rgb):
        if reference_points.ndim == 4:
            if reference_points.shape[2] != 1:
                raise ValueError('Sampling requires a single P4 level')
            reference_points = reference_points[:, :, 0]
        if (query.ndim != 3 or query.shape[0] != 1 or query.shape[2] != 256
                or reference_points.shape != (*query.shape[:2], 4)
                or memory.shape != (1, 48 * 48, 256) or rgb.ndim != 4 or rgb.shape[:2] != (1, 3)):
            raise ValueError('Expected one image, normalized cxcywh boxes and 48x48 P4 memory')

        # A 3x3 stencil spans the box rims. For tiny boxes keep opposing
        # probes at least one P4 cell apart to measure a local gradient.
        field = self._field(memory, rgb)
        center, wh = reference_points.split(2, -1)
        radius = (.45 * wh).clamp_min(.5 / 48)
        probes = center.unsqueeze(2) + radius.unsqueeze(2) * self.grid
        samples = F.grid_sample(field, probes * 2 - 1, padding_mode='border',
                                align_corners=False).transpose(1, 2)
        tl, top, tr, left, mid, right, bl, bottom, br = samples.unbind(-1)
        # Opposite-edge differences retain direction. The mixed difference
        # distinguishes the two diagonals for oblique, elongated targets.
        features = torch.cat([self.query(query), mid, samples.mean(-1),
                              .5 * (right - left), .5 * (bottom - top),
                              .25 * (tl + br - tr - bl), (48 * wh).clamp(.1, 48).log()], -1)
        h = self.fuse(features)
        # MSDeformAttn multiplies offsets by wh / (2 * points) for 4D boxes.
        # Thus each residual moves at most 0.2 box widths/heights per axis.
        return .4 * self.points * self.offset(h).tanh(), self.weight(h).tanh()
