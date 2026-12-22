"""Offline architecture adapter for the four RSI4EO HRSID-full mask models.

Design and state-dict layout: Yokoya Lab, University of Tokyo, RSI4EO.
https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full
https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/train/hrsid-full
Upstream code is MIT licensed. Released weights are CC BY-NC 4.0 and are not
included here. Respect the applicable licenses of the original base models.
Only the DINOv2 variant is used here. No DINOv3 parameters are required.

Inputs are NCHW with three normalized intensity channels plus a spatial
prompt. Outputs are raw logits. Apply the two sigmoids outside the models.
"""
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models as tv


# SHA256 LFS OIDs for hrsid-full/weights/<name>/ema.pth.
SHA256 = {
    "refiner_r50_context_full": "e8fa87d3d712327af6519919b26f7c04da4094d18902d64237a7546dc90dfb83",
    "refiner_r101_context_full": "14f64561450aac13cb62d236f504529ac6cc166c584c384ba43c537a20e423e7",
    "refiner_dinov2_context_full": "848c449903f9fbb8c87d3a5a011bb46235b1e732bb32d41cdc8d0a6254755475",
    "pixel_raw_context_full": "6a0b5f3cb626107652a4a2cf6b61ed84b10647749580e889e3e2ca59ff4d8d68",
}


def _resize(x, hw):
    return F.interpolate(x, size=hw, mode="bilinear", align_corners=False)


def _cbr(cin, cout, bias=False):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=bias),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class _DecodeLevel(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = _cbr(cin, cout)
        self.conv2 = _cbr(cout, cout)

    def forward(self, x, hw, skip):
        x = F.interpolate(x, size=hw, mode="nearest")
        if skip is not None:
            x = torch.cat((x, skip), dim=1)
        return self.conv2(self.conv1(x))


class _PyramidDecoder(nn.Module):
    def __init__(self, dims):
        super().__init__()
        widths = (dims[-1], 256, 128, 64, 32, 24)
        skips = tuple(reversed(dims[:-1])) + (0,)
        self.blocks = nn.ModuleList(
            _DecodeLevel(widths[i] + channels, widths[i+1])
            for i, channels in enumerate(skips)
        )

    def forward(self, features, hw):
        x = features[-1]
        for level, skip in zip(self.blocks, [*reversed(features[:-1]), None]):
            x = level(x, hw if skip is None else skip.shape[-2:], skip)
        return x


class _PromptUNet(nn.Module):
    """Four-channel ResNet stem, five expansion levels, binary mask and quality."""
    def __init__(self, depth):
        super().__init__()
        resnet = {34: tv.resnet34, 50: tv.resnet50, 101: tv.resnet101}[depth]
        encoder = resnet(weights=None)
        encoder.conv1 = nn.Conv2d(4, 64, 7, stride=2, padding=3, bias=False)
        # The checkpoint only contains the stem and four residual stages.
        del encoder.fc, encoder.avgpool
        self.encoder = encoder
        self.dims = (64, 64, 128, 256, 512) if depth == 34 else (64, 256, 512, 1024, 2048)
        self.decoder = _PyramidDecoder(self.dims)
        self.segmentation_head = nn.Sequential(nn.Conv2d(24, 1, 3, padding=1))
        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(self.dims[-1], 1)
        )
        self.detail = None
        if depth != 34:
            self.detail = nn.Sequential(
                *_cbr(28, 32, bias=True), *_cbr(32, 32, bias=True), nn.Conv2d(32, 1, 1)
            )

    def encode(self, image):
        enc = self.encoder
        stem = enc.relu(enc.bn1(enc.conv1(image)))
        levels = [stem]
        x = enc.maxpool(stem)
        for block in (enc.layer1, enc.layer2, enc.layer3, enc.layer4):
            x = block(x)
            levels.append(x)
        return levels

    def readout(self, image, levels):
        features = self.decoder(levels, image.shape[-2:])
        mask = self.segmentation_head(features)
        if self.detail is not None:
            mask = mask + self.detail(torch.cat((image, features), dim=1))
        return mask, self.classification_head(levels[-1])

    def forward(self, image):
        return self.readout(image, self.encode(image))


class _ViTPromptUNet(nn.Module):
    """DINOv2-L/14 residuals from layers 6, 12, 18 and 24 enter the four residual stages."""
    def __init__(self, vit):
        super().__init__()
        self.base = _PromptUNet(34)
        self.dino = vit
        self.gates = nn.Parameter(torch.zeros(4))
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(1024, c, 1, bias=False), nn.GroupNorm(32, c))
            for c in self.base.dims[1:]
        )

    def forward(self, image):
        levels = self.base.encode(image)
        grid = tuple(max(1, round(side / 14)) for side in image.shape[-2:])
        rgb = _resize(image[:, :3], tuple(14 * n for n in grid))
        states = self.dino(pixel_values=rgb, output_hidden_states=True, return_dict=True).hidden_states
        factors = self.gates.tanh()
        for j, proj in enumerate(self.projections, start=1):
            tokens = self.dino.layernorm(states[6*j])[:, 1:]
            feature = tokens.transpose(1, 2).reshape(image.shape[0], 1024, *grid)
            correction = _resize(proj(feature), levels[j].shape[-2:])
            levels[j] = levels[j] + factors[j-1] * correction
        return self.base.readout(image, levels)


def _pixel_stage(cin, cout, stride):
    layers = []
    for width, step in ((cin, stride), (cout, 1)):
        layers.extend((
            nn.Conv2d(width, cout, 3, stride=step, padding=1, bias=False),
            nn.GroupNorm(8, cout), nn.SiLU(),
        ))
    return nn.Sequential(*layers)


class _PixelCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        for letter, shape in zip("abcde", (
            (5, 32, 1), (32, 64, 2), (64, 128, 2), (192, 64, 1), (96, 32, 1)
        )):
            setattr(self, letter, _pixel_stage(*shape))
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, image, probability):
        fine = self.a(torch.cat((image, probability), dim=1))
        mid = self.b(fine)
        x = self.c(mid)
        for block, skip in ((self.d, mid), (self.e, fine)):
            x = block(torch.cat((_resize(x, skip.shape[-2:]), skip), dim=1))
        return torch.logit(probability.clamp(0.005, 0.995)) + self.out(x)


def _resolve_keys(state, expected):
    # Transformers 5.1 vs the release's 5.19. The projections themselves are
    # unchanged. Do not drop keys, reshape tensors, or accept partial weights.
    names = {
        ".attention.q_proj.": ".attention.attention.query.",
        ".attention.k_proj.": ".attention.attention.key.",
        ".attention.v_proj.": ".attention.attention.value.",
        ".attention.o_proj.": ".attention.output.dense.",
    }
    target = {}
    for key, value in state.items():
        if key not in expected and key.startswith("dino.encoder.layer."):
            for new, old in names.items():
                key = key.replace(new, old)
        if key in target:
            raise ValueError(f"Repeated destination key {key}")
        target[key] = value
    diff = target.keys() ^ expected.keys()
    if diff:
        raise ValueError(f"Unexpected model layout ({len(diff)} unmatched keys): {sorted(diff)[:4]}")
    return target


def load_refiner(root: Path, name: str) -> nn.Module:
    """Return an eval-mode CPU model from a verified local EMA checkpoint."""
    if name not in SHA256:
        raise ValueError(f"Unsupported refiner {name!r}")
    filename = Path(root) / (name + ".pth")
    digest = sha256()
    with filename.open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != SHA256[name]:
        raise ValueError(f"Checkpoint SHA256 mismatch for {name}")
    data = torch.load(filename, weights_only=True, map_location="cpu", mmap=True)
    if name == "refiner_dinov2_context_full":
        from transformers import Dinov2Config, Dinov2Model
        cfg = Dinov2Config(
            hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
            image_size=518, patch_size=14, layer_norm_eps=1e-6,
            attn_implementation="sdpa",
        )
    with torch.device("meta"):
        if name == "refiner_dinov2_context_full":
            model = _ViTPromptUNet(Dinov2Model(cfg))
        elif name == "pixel_raw_context_full":
            model = _PixelCorrection()
        else:
            model = _PromptUNet(50 if name == "refiner_r50_context_full" else 101)
    state = _resolve_keys(data["model"], model.state_dict())
    model.load_state_dict(state, strict=True, assign=True)
    return model.cpu().eval()
