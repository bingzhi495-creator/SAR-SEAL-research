"""Opt-in RF-DETR 1.12.0 SegmentationHead adapter for the existing GeoField.

Install on a complete FP32 head AFTER loading the baseline, BEFORE building
optimizer, EMA, DDP, compiling or exporting. This is a research prototype.
The repo root must be on sys.path so carrier.geofield_op can be imported.
"""
from collections import OrderedDict
from typing import Literal

import torch
from torch import nn
from carrier.geofield_op import GeoField


class ImagewiseKernel(nn.Module):
    """One kernel for each image. Preserve local saliency and the parameter count."""
    def __init__(self, generator: nn.Module):
        super().__init__()
        self.generator = generator

    def forward(self, x):
        coefficients = self.generator(x)
        # Same dense shape and downstream operations. Only the coefficients
        # entering the basis multiplication lose spatial variation.
        return coefficients.mean((-2, -1), keepdim=True).expand_as(coefficients)


def attach_geofield(head: nn.Module,
                    mode: Literal["local", "image", "uniform"] = "local",
                    *, kernel: int = 5, seed: int = 5202) -> GeoField:
    """Wrap only the last spatial block. Returns the new GeoField module.

    The caller decides whether to freeze the detector. If frozen, freeze it
    BEFORE calling this function. The baseline is the unmodified head.
    local: original shape kernels. image: one learned kernel per image.
    uniform: constant kernel and original capacity control's saliency.
    All modes remove the additive coordinate residual by freezing its gate at 0.
    """
    if mode not in ("local", "image", "uniform"):
        raise ValueError(f"Unknown mode: {mode}")
    if kernel < 3 or kernel % 2 == 0:
        raise ValueError("Use an odd kernel size >= 3.")
    if getattr(head, "_export", False):
        raise ValueError("Attach before export.")
    if not isinstance(getattr(head, "blocks", None), nn.ModuleList) or not len(head.blocks):
        raise TypeError("Expected RF-DETR SegmentationHead.blocks")
    old = head.blocks[-1]
    if hasattr(old, "geofield"):
        raise ValueError("A GeoField is already attached.")
    if not isinstance(getattr(old, "dwconv", None), nn.Conv2d):
        raise TypeError("Last block must be the original spatial DepthwiseConvBlock.")
    ref = old.dwconv.weight
    channels = old.dwconv.out_channels
    if ref.dtype != torch.float32:
        raise TypeError("Construct on FP32 weights. Validate mixed precision separately.")
    if not isinstance(head.spatial_features_proj, nn.Conv2d) or head.spatial_features_proj.in_channels != channels:
        raise TypeError("Expected the standard projection fed by the last spatial block.")

    # Preserve the CPU random stream so insertion cannot shift later initialization.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        with torch.device("cpu"):
            op = GeoField(c=channels, gen_mode="capacity" if mode == "uniform" else "shape",
                          d=16, r=64, m=8, k=kernel)
    op.requires_grad_(False)
    # gen_mode='shape' zeros coordinates but does NOT freeze gamma_pos.
    # An explicit freeze prevents a constant channel offset and unused gradients.
    with torch.no_grad():
        op.gamma_pos.zero_()
    op.gamma_shape.requires_grad_(True)
    for layer in [op.w0, op.gn, op.w1, op.wpos_sh]:
        layer.requires_grad_(True)
    if mode != "uniform":
        op.wk.requires_grad_(True)
        op.basis.requires_grad_(True)
        op.a.requires_grad_(True)
    if mode == "image":
        op.wk = ImagewiseKernel(op.wk)

    # Strict loading should not silently switch between uniform and local modes.
    op.register_buffer("arm_" + mode, torch.zeros((), dtype=torch.uint8))
    op.to(device=ref.device, dtype=ref.dtype)
    head.blocks[-1] = nn.Sequential(OrderedDict([
        ("original", old), ("geofield", op)
    ])).train(old.training)
    return op
