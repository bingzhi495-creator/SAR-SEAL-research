"""Matched protected-range ranking on ordinary public VH candidate windows."""

import argparse
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / "west_short_cnn_scene"
sys.path.insert(0, str(SOURCE))
spec = spec_from_file_location("_protected_range_scene_pipeline", SOURCE / "scene_train.py")
scene = module_from_spec(spec)
spec.loader.exec_module(scene)

CASES = (("center", 100), ("center", 300), ("offset", 100), ("offset", 300))
ARMS = ("original", "guard3", *(f"{arm}_{exposure}" for arm, exposure in CASES))
scene.ARMS = ARMS
LEARNING_RATE = .0005


def split_bands(windows):
    """Return the five-column left, center, and right strips, with gaps."""
    return torch.stack((windows[..., :5], windows[..., 6:11], windows[..., 12:]), dim=1)


def placebo_target(positions):
    """Select a side from integer candidate coordinates, independent of labels."""
    row, column = np.asarray(positions, dtype=np.uint64).T
    value = (row << np.uint64(32)) ^ column
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    value ^= value >> np.uint64(31)
    return torch.from_numpy((2 * (value & np.uint64(1))).astype(np.int64))


class RangeIsolation(nn.Module):
    """Learn one local encoder independently on each of three bands."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv2d(1, 8, (5, 3), stride=(4, 1), padding=(0, 1)),
            nn.Conv2d(8, 12, 3, padding=(0, 1)),
            nn.Conv2d(12, 16, 3, padding=(0, 1)),
        ])
        self.norms = nn.ModuleList([nn.GroupNorm(2, 8), nn.GroupNorm(3, 12), nn.GroupNorm(4, 16)])
        self.classifier = nn.Linear(128, 1)

    def forward(self, bands, target):
        features = bands.flatten(0, 1)
        for index, (layer, norm) in enumerate(zip(self.layers, self.norms, strict=True)):
            pad = 2 if index == 0 else 1
            features = F.silu(norm(layer(F.pad(features, (0, 0, pad, pad), mode="circular"))))
            if index < 2:
                features = F.max_pool2d(features, (2, 1))
        means = F.adaptive_avg_pool2d(features, (2, 2))
        maxima = F.adaptive_max_pool2d(features, (2, 2))
        vectors = torch.cat((means, maxima), dim=1).reshape(len(bands), 3, -1)
        target_vector = vectors[torch.arange(len(bands), device=bands.device), target]
        return self.classifier(1.5 * target_vector - .5 * vectors.sum(dim=1)).squeeze(1)


@torch.inference_mode()
def predict(model, bands, regions):
    return torch.cat([
        model(x, target) for x, target in zip(bands.split(64), regions.split(64), strict=True)
    ]).numpy()


def fit(r, project, data):
    day = scene.DATES[1]
    bank = r.engine.open_bank(data, project, day, "train")
    cal = r.engine.original(data, day, "full")
    assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
    indices, roles, _ = r.engine.labelled(data, project, day, bank.calls)
    known = roles > 0
    points = bank.calls[indices[known], 1:].astype(int)
    windows = scene.measure(r, project, data, day, points)
    ready = scene.eligible(windows)
    y = (roles[known][ready] == 2).astype(int)
    assert (int(y.sum()), int((y == 0).sum())) == (55, 58)
    labels = torch.as_tensor(y, dtype=torch.float32)
    bands = split_bands(torch.from_numpy(windows[ready, None]))
    regions = {"center": torch.ones(len(y), dtype=torch.long), "offset": placebo_target(points[ready])}
    step_exposure = {ceil(n * len(y) / scene.BATCH): n for n in (100, 300)}
    models = defaultdict(list)
    records = {}
    for seed in scene.SEEDS:
        batches = scene.balanced_batches(y, seed, max(step_exposure), scene.BATCH)
        for variant, target in regions.items():
            torch.manual_seed(seed)
            model = RangeIsolation()
            optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=.01)
            for step, rows in enumerate(batches, start=1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(bands[rows], target[rows]), labels[rows])
                loss.backward()
                optimizer.step()
                if step in step_exposure:
                    exposure = step_exposure[step]
                    checkpoint = RangeIsolation().eval()
                    checkpoint.load_state_dict(model.state_dict())
                    models[f"{variant}_{exposure}"].append(checkpoint)
                    record = records.setdefault(f"{variant}_{exposure}", {
                        "updates": step, "sample_slots": step * scene.BATCH,
                        "exposure_per_fit_sample": step * scene.BATCH / len(y), "balanced_fit_loss": [],
                    })
                    record["balanced_fit_loss"].append(
                        scene.balanced_loss(y, predict(checkpoint, bands, target)))
    return models, {
        "date": day, "train_and_calibration_candidate_overlap": 0,
        "ships": int(y.sum()), "explicit_nonships": int((y == 0).sum()),
        "window": [64, 17], "seeds": list(scene.SEEDS), "batch_size": scene.BATCH,
        "learning_rate": LEARNING_RATE, "parameters_per_model": sum(p.numel() for p in model.parameters()),
        "placebo_training_left": int((regions["offset"] == 0).sum()),
        "placebo_training_right": int((regions["offset"] == 2).sum()), "arms": records,
    }


def make_frame(r, cfar, project, data, day, models):
    calls = r.engine.original(data, day, "full")
    points, inverse = np.unique(calls[:, 1:].astype(int), axis=0, return_inverse=True)
    np.testing.assert_array_equal(calls[:, 1:], points[inverse])
    windows = scene.measure(r, project, data, day, points)
    ready = scene.eligible(windows)
    bands = split_bands(torch.from_numpy(windows[ready, None]))
    regions = {"center": torch.ones(len(bands), dtype=torch.long), "offset": placebo_target(points[ready])}
    scores = np.full((len(points), len(ARMS) - 1), np.nan)
    scores[ready, 0] = scene.guard3(windows[ready])
    for index, (arm, exposure) in enumerate(CASES, start=1):
        scores[ready, index] = np.mean([
            predict(model, bands, regions[arm]) for model in models[f"{arm}_{exposure}"]
        ], axis=0)
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in scene.DATES[:2])
    print(day, len(points), int(ready.sum()), flush=True)
    return graph, calls, scores[inverse]


def known_scores(r, cfar, data, scope, frames):
    groups = defaultdict(list)
    for day, (graph, calls, scores) in frames.items():
        high = calls[calls[:, 0] >= r.CUT]
        old, _ = cfar.measure(r, data, day, {scope: high})
        for proposal, legacy, (_, role, _, index) in zip(high, old[scope], graph.mark(high), strict=True):
            np.testing.assert_array_equal(proposal[1:], calls[index, 1:])
            if role not in ("tp", "explicit_nonship") or not np.isfinite(scores[index]).all():
                continue
            row = (role == "tp", *np.r_[calls[index, 0], scores[index]])
            groups["all_supported"].append(row)
            if not np.isfinite(legacy).all():
                groups["short_only"].append(row)
                groups[f"short_only_{day}"].append(row)
    result = {}
    for group, cases in groups.items():
        y, *columns = np.asarray(cases, dtype=float).T
        result[group] = {
            "ships": int(y.sum()), "explicit_nonships": int((y == 0).sum()),
            "auc": {arm: float(roc_auc_score(y, z)) for arm, z in zip(ARMS, columns, strict=True)},
        }
    return result


def run(project, data, out):
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    assert tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) == scene.DATES
    models, fit_record = fit(r, project, data)
    print("Training complete", fit_record, flush=True)
    early = {day: make_frame(r, cfar, project, data, day, models) for day in scene.DATES[:2]}
    lock = scene.freeze(r, cfar, early)
    lock.update(fit=fit_record, protocol_sha256=scene.digest(HERE / "PROTOCOL_ZH.md"),
                late_read_before_lock=False, formal_confirmation_scored=False)
    lock_path = out / "lock.json"
    r.engine.save(lock_path, lock)
    print("July locked", scene.digest(lock_path), flush=True)
    late = {day: make_frame(r, cfar, project, data, day, models) for day in scene.DATES[2:]}
    area, n = r.engine.SCOPES["full"]
    scene.known_scores = known_scores
    full = scene.replay(r, cfar, data, "full", late, n, area, lock)
    assert (full["original_nominal"]["tp"], full["original_nominal"]["fp"]) == (136, 631)
    short = full["known_at_high"]["short_only"]
    assert (short["ships"], short["explicit_nonships"]) == (21, 15)
    assert sum(x["candidates"] for x in full["support"].values()) == 30606
    assert sum(x["measured"] for x in full["support"].values()) == 25437
    r.engine.save(out / "results.json", {
        "full": full, "lock_sha256": scene.digest(lock_path), "formal_confirmation_scored": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.verify:
        import json

        names = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_west_range_isolation_") as root:
            output = Path(root)
            run(args.project, args.data, output)
            assert all((output / name).read_bytes() == (HERE / name).read_bytes() for name in names)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {name: scene.digest(HERE / name) for name in names},
            "formal_confirmation_scored": False,
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
