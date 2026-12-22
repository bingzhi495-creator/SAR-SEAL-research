"""Synthetic CPU interface checks only. Run as a module from the project root."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from .operators import NAMES, build


def run():
    torch.set_num_threads(4)
    torch.manual_seed(5202)
    head = SimpleNamespace(spatial_features_proj=nn.Conv2d(256, 256, 1).requires_grad_(False))
    x = torch.randn(2, 256, 19, 23)
    rgb = torch.rand(2, 3, 76, 92)
    query = torch.randn(2, 7, 256)
    boxes = torch.rand(2, 7, 4)
    boxes[0, 0, 2:] = 0
    full = (torch.randn(1, 256, 144, 144), torch.randn(1, 164, 256),
            torch.rand(1, 164, 4), torch.rand(1, 3, 576, 576))
    stats = {}
    for name in NAMES:
        torch.manual_seed(5202)
        op = build(name, head)
        args = (x, query, boxes, rgb)
        logit = getattr(op, "is_logit", False)
        with torch.no_grad():
            y = op(*full)
            assert torch.equal(y, y.new_zeros((1,164,144,144)) if logit else full[0]), name
        opt = torch.optim.AdamW(op.parameters(), lr=3e-4)
        grads = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            y = op(*args)
            expected = x.new_zeros(2, 7, 19, 23) if logit else x
            assert y.shape == expected.shape and torch.isfinite(y).all(), name
            assert torch.equal(y, expected) == (step == 0), name
            (y * torch.randn_like(y)).mean().backward()
            grad = {k: p.grad.norm().item() for k, p in op.named_parameters()}
            assert all(torch.isfinite(p.grad).all() for p in op.parameters()), name
            grads.append(sum(v > 0 for v in grad.values()))
            assert grads[-1] > 0
            opt.step()
        assert grads[-1] == len(list(op.parameters())), (name, grad)
        with torch.no_grad():
            op.eval()
            other = build(name, head).eval()
            other.load_state_dict(op.state_dict(), strict=True)
            y = op(*args)
            assert torch.equal(y, other(*args)), name
            one = op(*(a[1:] for a in args))
            torch.testing.assert_close(one, y[1:], atol=2e-5, rtol=1e-5)
        stats[name] = dict(trainable=sum(p.numel() for p in op.parameters()),
                           logit=logit, nonzero_gradient_tensors=grads,
                           full_initial_identity=True, strict_reload=True, batch_consistency=True)
        print(name, stats[name], flush=True)
    return dict(device="cpu", torch=torch.__version__, synthetic_only=True, arms=stats)


if __name__ == "__main__":
    out = Path("tmp/rf_ops_20261222/op_check")
    out.mkdir(parents=True, exist_ok=True)
    (out/"smoke.json").write_text(json.dumps(run(), indent=2), encoding="utf8")
