"""Train one small single-band CNN using paired bands from pre-2020 GFW crops."""
from collections import Counter
import hashlib
import json
import re
import sys
import zipfile

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve
import torch
from torch import nn
from acquire import ARCHIVE, LOCAL, OUT

sys.path.insert(0, str(LOCAL / "deps"))
import numcodecs

ZARR = "detection_tiles_v4.zarr"
SCENE = re.compile(r"(S1[AB])_IW_GRD[HF]_1S[DS][VH]_(\d{8})T\d{6}_\d{8}T\d{6}_(\d{6})_", re.I)


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


class Array:

    def __init__(self, z, prefix):
        self.z, self.key = z, prefix
        desc = json.loads(z.read(prefix + "/.zarray"))
        self.shape, self.chunk = desc["shape"], desc["chunks"]
        self.dtype = np.dtype(desc["dtype"])
        self.codec = numcodecs.get_codec(desc["compressor"])
        self.filter = numcodecs.get_codec(desc["filters"][0]) if desc["filters"] else None

    def chunk_at(self, group):
        suffix = ".".join(map(str, [group] + [0] * (len(self.shape) - 1)))
        raw = self.codec.decode(self.z.read(self.key + "/" + suffix))
        if self.filter:
            return self.filter.decode(raw)
        return np.frombuffer(raw, dtype=self.dtype).reshape(self.chunk)

    def roster(self):
        return np.concatenate(
            [self.chunk_at(i) for i in range((self.shape[0] - 1) // self.chunk[0] + 1)])[:self.shape[0]]

    def select(self, indices):
        out = np.empty((len(indices), *self.shape[1:]), dtype=self.dtype)
        groups = np.asarray(indices) // self.chunk[0]
        for group in np.unique(groups):
            mask = groups == group
            out[mask] = self.chunk_at(int(group))[indices[mask] % self.chunk[0]]
        return out


def ranks(x):
    shape = x.shape
    flat = x.reshape(*shape[:-2], -1)
    return ((rankdata(flat, axis=-1, method="average").reshape(shape) - 0.5) / flat.shape[-1] * 2 -
            1).astype("float32")


def cut(y, values):
    if len(set(y)) < 2:
        return None
    fp, tp, cuts = roc_curve(y, values, drop_intermediate=False)
    allowed = np.flatnonzero(np.isfinite(cuts))
    return float(cuts[allowed[np.argmax((tp - fp)[allowed])]])


def metrics(y, scores, cutoff):
    y, scores = np.asarray(y), np.asarray(scores)
    result = {"ship": int(y.sum()), "negative": int(len(y) - y.sum()), "threshold": cutoff}
    if len(set(y)) < 2:
        return {**result, "auroc": None, "ap": None, "balanced_accuracy": None}
    return {
        **result, "auroc":
        float(roc_auc_score(y, scores)),
        "ap":
        float(average_precision_score(y, scores)),
        "balanced_accuracy":
        float(balanced_accuracy_score(y, scores >= cutoff)) if cutoff is not None else None
    }


class Net(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 12, 5, padding=2), nn.BatchNorm2d(12), nn.SiLU(),
                                     nn.AvgPool2d(2), nn.Conv2d(12, 24, 3, padding=1),
                                     nn.BatchNorm2d(24), nn.SiLU(), nn.MaxPool2d(2),
                                     nn.Conv2d(24, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
                                     nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(512, 24),
                                     nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x):
        return self.encoder(x).flatten()


@torch.inference_mode()
def predict(model, x):
    if not len(x):
        return np.array([])
    model.eval()
    out = []
    for batch in torch.from_numpy(x).split(128):
        out.append(model(batch[:, None]).sigmoid().numpy())
    return np.concatenate(out)


def load_source():
    with zipfile.ZipFile(ARCHIVE) as z:
        indices = Array(z, ZARR + ".index/train/all/train").roster()
        identifiers = Array(z, ZARR + "/detect_id").roster()
        presence = Array(z, ZARR + "/presence").roster()
        records = []
        for idx in indices:
            m = SCENE.search(str(identifiers[idx]))
            assert m
            satellite, date, orbit = m.groups()
            if date[:4] in ("2017", "2018", "2019"):
                group = satellite.upper() + "_" + orbit
                fold = int(hashlib.sha256(group.encode("ascii")).hexdigest(), 16) % 5
                records.append([int(idx), int(presence[idx]), group, date[:4], fold == 0])
        assert set(r[1] for r in records) == {0, 1}
        train = [r for r in records if not r[4]]
        held = [r for r in records if r[4]]
        assert not {r[2] for r in train} & {r[2] for r in held}
        rng = np.random.default_rng(43)
        fit = []
        for y in (0, 1):
            bucket = [r for r in train if r[1] == y]
            pick = rng.permutation(len(bucket))[:1024]
            fit.extend(bucket[i] for i in pick)
        app = Array(z, ZARR + "/tiles")

        def read_rows(rows):
            all_tiles = app.select(np.array([r[0] for r in rows]))
            center = all_tiles[:, 24:56, 24:56].transpose(0, 3, 1, 2).astype("float32")
            valid = np.isfinite(center).all(axis=(1, 2, 3))
            radiometry = {}
            for i in range(2):
                sample = center[valid, i].flatten()
                radiometry[str(i)] = {
                    "p0_p01_p50_p99_p100": np.percentile(sample, [0, 1, 50, 99, 100]).tolist(),
                    "zero_fraction": float(np.mean(sample == 0))
                }
            keep = [r for r, admitted in zip(rows, valid) if admitted]
            return (ranks(center[valid]), np.array([r[1] for r in keep]), keep, radiometry)

        a, ya, fit_rows, ra = read_rows(fit)
        b, yb, held_rows, rb = read_rows(held)

    def describe(rows):
        return {
            "samples": len(rows),
            "orbits": len({r[2]
                           for r in rows}),
            "classes": dict(Counter(r[1] for r in rows)),
            "years": dict(Counter(r[3] for r in rows))
        }

    summary = {
        "eligible": describe(records),
        "fit_pool": describe(train),
        "fit": describe(fit_rows),
        "holdout_pool": describe(held),
        "holdout": describe(held_rows),
        "original_train_pool": len(indices),
        "fit_central_raw_ranges": ra,
        "holdout_central_raw_ranges": rb
    }
    return a, ya, b, yb, summary


def main():
    torch.set_num_threads(2)
    torch.manual_seed(43)
    rng = np.random.default_rng(43)
    a, ya, b, yb, summary = load_source()
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    lossfun = nn.BCEWithLogitsLoss()
    pos, neg = np.flatnonzero(ya), np.flatnonzero(ya == 0)
    loss_log = []
    for epoch in range(8):
        total = 0.
        for _ in range(64):
            ids = rng.permutation(np.r_[rng.choice(pos, 16), rng.choice(neg, 16)])
            x = np.rot90(a[ids], int(rng.integers(4)), axes=(-2, -1))
            if rng.integers(2):
                x = x[..., ::-1]
            inp = torch.from_numpy(np.ascontiguousarray(x)).reshape(-1, 1, 32, 32)
            y = torch.from_numpy(np.repeat(ya[ids], 2).astype("float32"))
            opt.zero_grad()
            loss = lossfun(model(inp), y)
            loss.backward()
            opt.step()
            total += loss.item()
        loss_log.append(total / 64)
    model.eval()
    torch.save(model.state_dict(), LOCAL / "model.pt")
    scores = [predict(model, b[:, k]) for k in range(2)]
    scores.append(np.mean(scores, axis=0))
    # Simulate an unknown single target polarization with an equal mixture on source validation.
    common_cut = cut(np.tile(yb, 2), np.concatenate(scores[:2]))
    summary.update({
        "parameters": sum(p.numel() for p in model.parameters()),
        "updates": 512,
        "mean_training_bce_per_epoch": loss_log,
        "source_single_band_threshold": common_cut,
        "source_holdout_at_fixed_half": {
            k: metrics(yb, v, .5)
            for k, v in zip(("band0", "band1", "mean"), scores)
        },
        "constant": metrics(yb, np.ones(len(yb)), .5)
    })
    save("source.json", summary)


if __name__ == "__main__":
    main()
