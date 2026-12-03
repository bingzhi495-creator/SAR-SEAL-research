"""Extend the ordinary West short-window CNN along its original low-rate trajectory."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ORIGINAL = PUBLIC / "west_short_cnn_scene"
sys.path.insert(0, str(ORIGINAL))
import scene_train as scene

EXTRA = "cnn_500_lower"
EXTENSION_SEED_OFFSET = 500_000


def train(r, project, data):
    day = scene.DATES[1]
    bank = r.engine.open_bank(data, project, day, "train")
    cal = r.engine.original(data, day, "full")
    if set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])):
        raise ValueError("Training and calibration centers overlap")
    ids, roles, _ = r.engine.labelled(data, project, day, bank.calls)
    known = roles > 0
    target = (roles[known] == 2).astype(int)
    rd = scene.measure(r, project, data, day, bank.calls[ids[known], 1:].astype(int))
    usable = scene.eligible(rd)
    y, x = target[usable], torch.from_numpy(rd[usable, None])
    labels = torch.as_tensor(y, dtype=torch.float32)
    if (int(y.sum()), int((y == 0).sum())) != (55, 58):
        raise ValueError("The original 113 known fit candidates changed")

    batch_size = scene.BATCH
    e100, e300, e500 = (ceil(k * len(y) / batch_size) for k in (100, 300, 500))
    schedules = {
        .002: {180: "cnn_180", e100: "cnn_100"},
        .0005: {e100: "cnn_100_lower", e300: "cnn_300_lower", e500: EXTRA},
    }
    models = defaultdict(list)
    receipt = dict(
        known_candidates_before_window_check=[int(target.sum()), int((target == 0).sum())],
        ships=int(y.sum()), explicit_nonships=int((y == 0).sum()), date=day,
        train_and_calibration_candidate_overlap=0, window=[64, 17],
        batch_size=batch_size, seeds=list(scene.SEEDS), arms={},
    )
    for seed in scene.SEEDS:
        prefix = scene.balanced_batches(y, seed, e300, batch_size)
        tail = scene.balanced_batches(y, seed + EXTENSION_SEED_OFFSET, e500 - e300, batch_size)
        all_batches = np.vstack((prefix, tail))
        if not np.all(y[all_batches].sum(1) == batch_size // 2):
            raise ValueError("The appended batches changed the class exposure ratio")
        for rate, steps in schedules.items():
            torch.manual_seed(seed)
            model = scene.CompactCNN()
            optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
            for epoch, batch in enumerate(all_batches[:max(steps)], start=1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x[batch]), labels[batch])
                loss.backward()
                optimizer.step()
                if epoch in steps:
                    arm = steps[epoch]
                    checkpoint = scene.CompactCNN()
                    checkpoint.load_state_dict(model.state_dict())
                    checkpoint.eval()
                    models[arm].append(checkpoint)
                    record = receipt["arms"].setdefault(arm, {
                        "lr": rate, "updates": epoch, "sample_slots": epoch * batch_size,
                        "exposure_per_fit_sample": epoch * batch_size / len(y), "balanced_fit_loss": [],
                    })
                    record["balanced_fit_loss"].append(scene.balanced_loss(y, scene.predict(checkpoint, x)))
    return models, receipt


def blob(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def emit(path, value, verify):
    payload = blob(value)
    if verify:
        if payload != path.read_bytes():
            raise ValueError(f"Independent rerun differs for {path.name}")
    else:
        path.write_bytes(payload)
    return sha256(payload).hexdigest()


def unchanged(rebuilt, old, path=()):
    """Check the historical structure, allowing extra new-branch keys."""
    if isinstance(old, dict):
        for key, value in old.items():
            unchanged(rebuilt[key], value, (*path, key))
    elif rebuilt != old:
        raise ValueError(f"Historical receipt failed exact replay: {'/'.join(path)}")


def run(project, data, verify):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    original_arms = scene.ARMS
    models, fit = train(r, project, data)
    old_lock = json.loads((ORIGINAL / "lock.json").read_bytes())
    unchanged(fit, old_lock["fit"], ("fit",))
    print("Exact match to all original fitting receipts", flush=True)
    scene.ARMS = (*original_arms, EXTRA)
    early = {d: scene.make_frames(r, cfar, project, data, d, ("full",), models)["full"]
             for d in scene.DATES[:2]}
    lock = scene.freeze(r, cfar, early)
    unchanged(lock["arms"], old_lock["arms"], ("calibration",))
    unchanged(lock["original_early"], old_lock["original_early"], ("original_early",))
    unchanged([x[:-1] for x in lock["scale"]], old_lock["scale"], ("scale",))
    lock.update(
        fit=fit,
        protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        prior_lock_sha256=sha256((ORIGINAL / "lock.json").read_bytes()).hexdigest(),
        historical_fit_and_lock_exact=True,
        appended_balanced_seed_offset=EXTENSION_SEED_OFFSET,
        late_read_before_lock=False,
        weights_written=False,
        formal_confirmation_scored=False,
    )
    lock_id = emit(HERE / "lock.json", lock, verify)
    print("July lock saved", lock_id, flush=True)
    late = {d: scene.make_frames(r, cfar, project, data, d, tuple(r.engine.SCOPES), models)
            for d in scene.DATES[2:]}
    scopes = {s: scene.replay(r, cfar, data, s, {d: value[s] for d, value in late.items()}, n, area, lock)
              for s, (area, n) in r.engine.SCOPES.items()}
    old_result = json.loads((ORIGINAL / "results.json").read_bytes())
    unchanged(scopes, old_result["scopes"], ("late_evaluation",))
    result_id = emit(HERE / "results.json", dict(scopes=scopes, lock_sha256=lock_id,
                         original_evaluation_exact=True, formal_confirmation_scored=False), verify)
    if verify:
        emit(HERE / "verification.json",
             dict(byte_exact={"lock.json": lock_id, "results.json": result_id},
                  original_fit_calibration_and_evaluation_exact=True, formal_confirmation_scored=False), False)
    print("Results", result_id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.project, args.data, args.verify)
