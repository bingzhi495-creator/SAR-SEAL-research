"""CPU-only checks on synthetic inputs. Run with --source <UNet++ source root>."""
import argparse
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "rfdetr_ops_20261222")]
from query_quality import Quality, quality_loss, _supervision


def test_targets():
    z = torch.full((1, 164, 144, 144), -1.)
    ids = torch.tensor([[8, 6, 2, 4, 7]])
    z[0, [8, 6, 2, 7, 9]] = 1.
    gt = torch.zeros((5, 1, 800, 800))
    for y, height in zip(gt, (400, 600, 760, 800, 399)):
        y[:, :height] = 1.
    logits = torch.full((1, 164, 2), -10.)
    logits[0, 9, 0] = 10.
    target, weight = _supervision(z, logits, ids, gt)
    torch.testing.assert_close(target[0, ids[0]], torch.tensor([.1, .6, 1., 0., 0.]))
    assert target[0, 9] == 0 and torch.all(weight[0, ids[0]] == 1)
    q = torch.zeros_like(target, requires_grad=True)
    quality_loss(q, z, logits, ids, gt).backward()
    assert q.grad[0, 2] < 0 < q.grad[0, 3] < q.grad[0, 9]
    assert torch.isfinite(quality_loss(q, z, logits, ids[:, :0], gt[:0]))


def check_arms(source):
    from source_heads import modules
    ops = modules(source)
    torch.manual_seed(5202)
    q = torch.randn(1, 164, 256)
    x = torch.randn(1, 256, 144, 144)
    z = torch.randn(1, 164, 144, 144) - 2
    z[0, 0].fill_(-1000.)
    z[0, 1].fill_(1000.)
    boxes = torch.rand(1, 164, 4)
    boxes[0, 0, 2:] = 0
    logits = torch.randn(1, 164, 2)
    rgb = torch.rand(1, 3, 576, 576)
    ids = torch.tensor([[1, 0]])
    gt = torch.ones(2, 1, 800, 800)
    args = q, x, z, boxes, logits, rgb
    for kind in ("plain", "lie", "shuffle"):
        torch.manual_seed(5217)
        head = Quality(kind, ops)
        out = head(*args)
        assert out.shape == (1, 164) and torch.isfinite(out).all()
        loss = quality_loss(out, z, logits, ids, gt)
        loss.backward()
        active = [(k, p) for k, p in head.named_parameters() if p.requires_grad]
        for name, p in active:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        with torch.no_grad():
            head.eval()
            reference = head(*args)
            order = torch.randperm(164)
            other = head(q[:, order], x, z[:, order], boxes[:, order], logits[:, order], rgb)
            torch.testing.assert_close(reference[:, order], other)
        print(kind, sum(p.numel() for _, p in active), float(loss.detach()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    test_targets()
    check_arms(args.source)
