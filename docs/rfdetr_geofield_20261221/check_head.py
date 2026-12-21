"""CPU synthetic checks of the mask-head interface. Does not run a detector.

From the repository root with RF-DETR 1.12.0 and torch installed:
python -m docs.rfdetr_geofield_20261221.check_head
"""
import copy
import json

import torch
from .rf_geofield import attach_geofield


def check(head_class, source="installed rfdetr 1.12.0"):
    torch.manual_seed(37)
    torch.set_num_threads(3)
    info = {"source": source, "torch": str(torch.__version__), "device": "CPU FP32",
            "scope": "synthetic tensors; mask head only; no checkpoints, AP or ONNX file",
            "input_seed": 37, "adapter_seed": 5202, "kernel": 5, "modes": {}}
    baseline = head_class(in_dim=256, num_blocks=4, downsample_ratio=4).eval()
    # Shape-matched to the deployment input and project query count.
    x = torch.randn(1, 256, 36, 36)
    hs = [torch.randn(1, 164, 256) for _ in range(4)]
    size = (576, 576)
    with torch.no_grad():
        ref = baseline(x, hs, size, final_layer_only=True)[0]
        model = copy.deepcopy(baseline)
        op = attach_geofield(model)
        y = model(x, hs, size, final_layer_only=True)[0]
        assert torch.equal(y, ref)
        assert y.shape == (1, 164, 144, 144)
        info["eval_logits"] = list(y.shape)
        info["zero_gate_max_abs_error_576"] = float((y-ref).abs().max())
        del y, ref
        # Training returns the two factors instead of dense 2132 x 144 x 144 masks.
        model.train()
        sparse = model.sparse_forward(x, [torch.randn(1, 164*13, 256) for _ in range(4)], size)
        assert sparse[-1]["spatial_features"].shape == (1, 256, 144, 144)
        assert sparse[-1]["query_features"].shape == (1, 2132, 256)
        info["train_sparse"] = {k: list(v.shape) for k, v in sparse[-1].items()}
        del sparse, model, op

    # Non-square inputs exercise dynamic shapes, loss-side factors and export math.
    x = torch.randn(2, 256, 4, 5)
    hs = [torch.randn(2, 7, 256) for _ in range(4)]
    size = (64, 80)
    info["small_input_hw"] = list(size)
    with torch.no_grad():
        base_all = baseline(x, hs, size)
        base_enc = baseline(x, hs[:1], size, skip_blocks=True)[0]
    post_step = {}
    for mode in ["local", "image", "uniform"]:
        model = copy.deepcopy(baseline).requires_grad_(False)
        state = torch.get_rng_state()
        op = attach_geofield(model, mode)
        assert torch.equal(state, torch.get_rng_state())
        try:
            attach_geofield(model, mode)
        except ValueError:
            pass
        else:
            raise AssertionError("Double insertion accepted")
        assert not op.gamma_pos.requires_grad
        active = [p for p in model.parameters() if p.requires_grad]
        stats = {"stored_parameters": sum(p.numel() for p in op.parameters()),
                 "trainable_parameters": sum(p.numel() for p in active)}
        info["modes"][mode] = stats
        with torch.no_grad():
            assert all(torch.equal(y, z) for y, z in zip(model(x, hs, size), base_all, strict=True))
        # Controlled gate update to verify gradients, not a training recipe.
        model.train()
        for step in range(2):
            model.zero_grad(set_to_none=True)
            parts = model.sparse_forward(x, hs, size)[-1]
            logits = torch.einsum("bchw,bnc->bnhw", parts["spatial_features"],
                                  parts["query_features"]) + parts["bias"]
            loss = logits.square().mean()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in active)
            if step == 0:
                g = op.gamma_shape.grad.item()
                stats["gate_grad_first"] = g
                assert abs(g) > 1e-9
                if mode != "uniform":
                    assert op.basis.grad.count_nonzero() == 0
                with torch.no_grad():
                    op.gamma_shape.add_(op.gamma_shape.grad, alpha=-.001)
            elif mode != "uniform":
                norm = op.basis.grad.norm().item()
                assert norm > 0
                stats["basis_grad_norm_second"] = norm
        assert op.gamma_pos.item() == 0. and op.gamma_pos.grad is None
        model.eval()
        with torch.no_grad():
            outputs = model(x, hs, size)
            assert len(outputs) == 4
            assert all(torch.equal(outputs[i], base_all[i]) for i in range(3))
            assert torch.equal(base_enc, model(x, hs[:1], size, skip_blocks=True)[0])
            final = model(x, hs, size, final_layer_only=True)[0]
            assert torch.equal(final, outputs[-1])
            assert not torch.equal(final, base_all[-1])
            post_step[mode] = final.clone()
            torch.testing.assert_close(final, logits)
            stats["max_change_last_after_gate_step"] = float((final-base_all[-1]).abs().max())
            restored = copy.deepcopy(baseline)
            attach_geofield(restored, mode)
            restored.load_state_dict(model.state_dict(), strict=True)
            assert torch.equal(restored(x, hs, size)[-1], final)
            model.export()
            exported = model(x, hs[-1:], size)[0]
            torch.testing.assert_close(exported, final, rtol=1e-5, atol=1e-5)
            stats["export_forward_max_abs_error"] = float((exported-final).abs().max())
    assert info["modes"]["local"]["trainable_parameters"] == info["modes"]["image"]["trainable_parameters"]
    assert not torch.equal(post_step["local"], post_step["image"])
    info["passed"] = ["distinct local/image outputs", "initial identity", "sparse factors", "first gate gradient",
                      "post-gate gradients", "encoder bypass", "auxiliary layers unchanged",
                      "only final mask changed", "strict reload", "export forward", "double insertion rejected"]
    return info


if __name__ == "__main__":
    from rfdetr.models.heads.segmentation import SegmentationHead
    print(json.dumps(check(SegmentationHead), indent=2))
