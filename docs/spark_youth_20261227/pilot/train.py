"""UCI Robot Execution Failures. Offline post-trigger diagnosis, no motion control.
Source: https://doi.org/10.24432/C5M89N (Lopes & Camarinha-Matos, CC BY 4.0).
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import zipfile
import numpy as np
import torch
from torch import nn

URL = "https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip"
SHA = "cdfbe0b260f4a21c5249fe0da4b1baf4041959663a9182253885ee1f41a4568e"
SEEDS = (17, 29, 43)
TASKS = {"lp1": 88, "lp4": 117, "lp5": 164}


def read(path, task):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Dataset checksum mismatch. Verify UCI version.")
    with zipfile.ZipFile(path) as z:
        rows = [r.split() for r in re.split(r'\n\s*\n', z.read(task + ".data").decode().strip())]
    assert len(rows) == TASKS[task] and all(len(r) == 91 for r in rows)
    labels, y = np.unique([r[0] for r in rows], return_inverse=True)
    x = np.array([r[1:] for r in rows], dtype=np.float32).reshape(-1, 15, 6)
    return x, y.astype("int64").reshape(-1), labels.tolist()


def split(x, y):
    # Same five disjoint test sets for all models and seeds. No model selection.
    rng = np.random.default_rng(2026)
    fold = np.full(len(y), -1)
    for k in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == k))
        fold[ids] = np.arange(len(ids)) % 5
    # Preserve ambiguous records. Assign exact duplicates to their first occurrence's fold.
    _, first, inv = np.unique(x.reshape(len(x), -1), axis=0, return_index=True, return_inverse=True)
    fold = fold[first[inv.reshape(-1)]]
    for i in range(5):
        assert set(y[fold == i]) == set(y)
        assert not {r.tobytes() for r in x[fold == i]} & {r.tobytes() for r in x[fold != i]}
    return fold


def features(x):
    # six statistics per channel. Order matches the embedded C implementation.
    return np.concatenate([x.mean(1), x.min(1), x.max(1), x[:, 0], x[:, -1],
                           np.abs(np.diff(x, axis=1)).mean(1)], axis=1)


def fit(x, y, train, seed, family, channels, device):
    torch.manual_seed(seed)
    tx = torch.as_tensor(features(x), device=device)
    ty = torch.as_tensor(y, device=device)
    ids = torch.as_tensor(np.flatnonzero(train), device=device)
    mu, sd = tx[ids].mean(0), tx[ids].std(0, unbiased=False).clamp(min=1e-5)
    scale = torch.tensor(np.tile([1] * channels + [0] * (6-channels), 6),
                         dtype=torch.float32, device=device) / sd
    z = (tx - mu) * scale
    classes = len(np.unique(y))
    if family == "linear":
        net = nn.Sequential(nn.Linear(36, classes))
    else:
        net = nn.Sequential(nn.Linear(36, 16), nn.ReLU(), nn.Linear(16, classes))
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(weight=1.0 / torch.bincount(ty[ids]).float())
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss = criterion(net(z[ids]), ty[ids])
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = net(z).argmax(1).cpu().numpy()
    return p, net.eval().cpu(), mu.cpu().numpy(), scale.cpu().numpy()


def measure(y, pred, k):
    matrix = np.zeros((k, k), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    return (2 * np.diag(matrix) / (matrix.sum(0) + matrix.sum(1))).mean(), matrix


def array(name, data):
    a = np.ravel(data)
    return f"static const float {name}[{len(a)}] = {{" + ",".join("%.9ef" % v for v in a) + "};\n"


class Inference(nn.Module):
    def __init__(self, model, mu, scale):
        super().__init__()
        self.model = model
        self.register_buffer("mu", torch.from_numpy(mu))
        self.register_buffer("scale", torch.from_numpy(scale))

    def forward(self, x):
        z = torch.cat([x.mean(1), x.amin(1), x.amax(1), x[:, 0], x[:, -1],
                       torch.abs(x[:, 1:] - x[:, :-1]).mean(1)], dim=1)
        return self.model((z - self.mu) * self.scale)


def export(out, x, labels, model, mu, scale):
    # Fold-0 demo only, never used to select a model. Replay all rows solely for parity.
    infer = Inference(model, mu, scale).eval()
    xt = torch.from_numpy(x)
    data = "#pragma once\n// UCI LP1 only. Order: " + ", ".join(labels) + "\n"
    for key, a in zip(["u_mean", "u_scale", "u_w1", "u_b1", "u_w2", "u_b2"],
                      [mu, scale] + [p.detach().numpy() for p in model.parameters()]):
        data += array(key, a)
    (out / "weights.h").write_text(data, encoding="ascii")
    np.savez(out / "replay.npz", x=x, logits=infer(xt).detach().numpy())
    torch.onnx.export(infer, xt[:1], str(out / "lp1.onnx"), opset_version=17,
                      input_names=["window"], output_names=["logits"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=Path("local/robot.zip"))
    parser.add_argument("--out", type=Path, default=Path("local"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.zip.exists():
        args.zip.parent.mkdir(exist_ok=True, parents=True)
        urllib.request.urlretrieve(URL, args.zip)
    torch.set_num_threads(1)
    if args.device == "cuda":
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = False
    results = {"device": args.device, "torch": str(torch.__version__), "numpy": np.__version__,
               "split_seed": 2026, "seeds": SEEDS, "epochs": 80, "sha256": SHA, "tasks": {}}
    for task in TASKS:
        x, y, labels = read(args.zip, task)
        fold = split(x, y)
        run = {"classes": labels, "counts": np.bincount(y).tolist(),
               "unique_windows": int(len(np.unique(x.reshape(len(x), -1), axis=0))),
               "test_sizes": np.bincount(fold).tolist(), "models": {}}
        for family in ("linear", "mlp"):
            for ch in (3, 6):
                fs, cms = [], []
                for seed in SEEDS:
                    oof = np.full_like(y, -1)
                    for i in range(5):
                        pred, model, mu, scale = fit(x, y, fold != i, seed, family, ch, args.device)
                        oof[fold == i] = pred[fold == i]
                        if (task, family, ch, seed, i) == ("lp1", "mlp", 6, SEEDS[0], 0) and not args.no_export:
                            export(args.out, x, labels, model, mu, scale)
                    assert np.all(oof >= 0)
                    score, cm = measure(y, oof, len(labels))
                    fs.append(float(score))
                    cms.append(cm.tolist())
                tag = family + str(ch)
                run["models"][tag] = {"macro_f1": fs, "mean": float(np.mean(fs)),
                                     "sd_seed": float(np.std(fs, ddof=1)), "confusion": cms}
                print(task, tag, "%.4f +/- %.4f" % (np.mean(fs), np.std(fs, ddof=1)), flush=True)
        results["tasks"][task] = run
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
