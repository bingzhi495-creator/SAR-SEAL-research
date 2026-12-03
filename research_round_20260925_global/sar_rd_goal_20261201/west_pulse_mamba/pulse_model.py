"""Equal-budget Mamba v1 and temporal convolution on 32 real RD pulse-pair tokens."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pulse_input import HERE
from axis_features import model

ARMS = ("conv", "mamba", "mamba_shuffled")
PERMUTATIONS = np.argsort(np.random.default_rng(20261204).random((4096, 32)), axis=1)


class TemporalConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Conv1d(8, 8, 3, padding=1)
        self.project = nn.Sequential(nn.Linear(8, 10), nn.Tanh(), nn.Linear(10, 8))
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        y = x + torch.tanh(self.local(x.transpose(1, 2)).transpose(1, 2))
        return self.norm(y + self.project(y))


class PulseHead(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.input = nn.Linear(6, 8)
        self.use_mamba = kind != "conv"
        if self.use_mamba:
            from transformers import MambaConfig, MambaModel
            config = MambaConfig(vocab_size=1, hidden_size=8, state_size=4, expand=1,
                                 num_hidden_layers=1, conv_kernel=3, time_step_rank=2,
                                 use_cache=False)
            self.mixer = MambaModel(config)
            self.mixer.embeddings = nn.Identity()
        else:
            self.mixer = TemporalConv()
        self.out = nn.Linear(17, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, math.log(.02/.98))

    def forward(self, pulse, original):
        x = self.input(pulse)
        if self.use_mamba:
            x = self.mixer(inputs_embeds=x, use_cache=False).last_hidden_state
        else:
            x = self.mixer(x)
        pooled = torch.cat((x.mean(dim=1), x.amax(dim=1), original[:, None]), dim=1)
        return model.MAX_PENALTY * torch.sigmoid(self.out(pooled).flatten())


def reorder(x, calls):
    row, col = calls[:, 1:].astype("int64").T
    lookup = ((row * 179424673) ^ (col * 106039)) % len(PERMUTATIONS)
    return np.take_along_axis(x, PERMUTATIONS[lookup, :, None], axis=1)


def ordered_inputs(arm, pulses, calls):
    return reorder(pulses, calls) if arm == "mamba_shuffled" else pulses


def load_labeled_rows(data, folder=HERE):
    path = HERE.parent / "west_nested_rd_rerank" / "rank.py"
    spec = importlib.util.spec_from_file_location("baseline_anchors", path)
    rank = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rank)
    return rank.labeled_rows(data, folder)


def fit(data, cutoff, folder=HERE, arms=ARMS, transform=ordered_inputs, norm_arm="mamba",
        *, updates=model.UPDATES):
    if updates < 1:
        raise ValueError("At least one optimizer update is required")
    calls, pulses, role, initial = load_labeled_rows(data, folder)
    score = torch.from_numpy(calls[:, 0].astype("f4"))
    boats = torch.from_numpy(role == 1)
    nonships = torch.from_numpy(role == 0)
    weak = torch.from_numpy(role == 2)
    active_boats, active_nonships = boats & (score >= cutoff), nonships & (score >= cutoff)
    assert active_boats.any() and active_nonships.any() and weak.any()
    buffer = torch.minimum((score[active_boats]-cutoff)/2, torch.full_like(score[active_boats], .1))
    for_scale = transform(norm_arm, pulses, calls)
    center = for_scale.mean(axis=(0, 1))
    scale = np.maximum(for_scale.std(axis=(0, 1)), .1)
    s_center = float(score.mean())
    s_scale = max(float(score.std(unbiased=False)), .1)
    orig = ((score-s_center)/s_scale).clamp(-5, 5)
    values = np.clip((pulses-center)/scale, -5, 5).astype("f4")
    records = {}
    saved = {}
    lengths = {}
    for arm in arms:
        current = torch.from_numpy(transform(arm, values, calls))
        lengths[arm] = current.shape[1]
        records[arm] = {}
        for seed in model.SEEDS:
            begin = time.perf_counter()
            torch.manual_seed(seed)
            net = PulseHead(arm)
            opt = torch.optim.AdamW(net.parameters(), lr=.010, weight_decay=.03)
            trace = []
            for _ in range(updates):
                opt.zero_grad()
                penalty = net(current, orig)
                corrected = score - penalty
                keep = F.softplus((cutoff+buffer-corrected[active_boats])/.15).mean()
                drop = F.softplus((corrected[active_nonships]-cutoff+.10)/.15).mean()
                loss = (8*keep+drop)/9 + .10*penalty[boats].mean()
                loss = loss + .10*penalty[weak].mean() + .03*penalty.square().mean()
                loss.backward()
                opt.step()
                trace.append(float(loss.detach()))
            assert len(trace) == updates and np.isfinite(trace).all()
            assert updates == 1 or trace[-1] < trace[0]
            saved[f"{arm}_{seed}"] = net.state_dict()
            records[arm][str(seed)] = dict(parameters=sum(p.numel() for p in net.parameters()),
                initial_loss=trace[0], final_update_loss=trace[-1],
                training_seconds=round(time.perf_counter()-begin, 3))
            print(arm, seed, records[arm][str(seed)], flush=True)
    cache = data / folder.name
    np.savez(cache/"scales.npz", center=center, scale=scale, s_center=s_center, s_scale=s_scale)
    torch.save(saved, cache/"weights.pt")
    model.prior.put("training.json", dict(source_date="20200724", original_roles=initial,
        trained_roles=Counter(role.tolist()), active_boats=int(active_boats.sum()),
        active_nonships=int(active_nonships.sum()), reference_threshold=cutoff,
        seeds=model.SEEDS, updates=updates, architectures=records, transformers="4.48.3",
        torch=torch.__version__, time_steps=pulses.shape[1], input_features=6,
        time_steps_by_arm=lengths, scale_computed_from_arm=norm_arm, cpu_threads=torch.get_num_threads()))


def prepare_models(cache, arms=ARMS):
    stored = torch.load(cache/"weights.pt", map_location="cpu", weights_only=True)
    result = {}
    for arm in arms:
        result[arm] = []
        for seed in model.SEEDS:
            net = PulseHead(arm)
            net.load_state_dict(stored[f"{arm}_{seed}"])
            result[arm].append(net.eval())
    return result


def replay(data, day, nets, folder=HERE, transform=ordered_inputs):
    cache = data / folder.name
    scopes = ("full",) if day in model.prior.EARLY else ("full", "sub")
    stats = {}
    for scope in scopes:
        calls = model.original(day, data, scope)
        outputs = {"ordinary": calls}
        support = np.zeros(len(calls), bool)
        wall = {}
        if day == "20200719":
            outputs.update({k: calls for k in nets})
        else:
            with (np.load(cache/f"{day}_features.npz", allow_pickle=False) as view,
                  np.load(cache/"scales.npz", allow_pickle=False) as scales,
                  np.load(data/"west_range_doppler_joint"/f"{day}_features.npz", allow_pickle=False) as axis):
                np.testing.assert_array_equal(view[scope+"_calls"], axis[scope+"_calls"])
                for tail in ("measured", "nominal"):
                    current, previous = view[scope+"_"+tail], axis[scope+"_"+tail]
                    if folder == HERE:
                        np.testing.assert_array_equal(current, previous)
                    else:
                        assert np.all(current <= previous)
                np.testing.assert_array_equal(view[scope+"_calls"], calls)
                support = view[scope+"_measured"]
                v = view[scope+"_features"][support]
                v = np.clip((v-scales["center"])/scales["scale"], -5, 5).astype("f4")
                init = (calls[support, 0]-scales["s_center"])/scales["s_scale"]
                init = torch.from_numpy(np.clip(init, -5, 5).astype("f4"))
                ordered_calls = calls[support]
            for arm in nets:
                begin = time.perf_counter()
                tensor = torch.from_numpy(transform(arm, v, ordered_calls))
                with torch.inference_mode():
                    penalty = np.concatenate([torch.stack(
                        [net(tensor[i:i+512], init[i:i+512]) for net in nets[arm]]).mean(dim=0).numpy()
                        for i in range(0, len(tensor), 512)])
                score = calls[:, 0].copy()
                score[support] -= penalty
                assert np.all(score <= calls[:, 0]) and np.all(np.isfinite(score))
                np.testing.assert_array_equal(score[~support], calls[~support, 0])
                order = np.argsort(-score, kind="stable")
                outputs[arm] = np.column_stack((score[order], calls[order, 1:]))
                np.testing.assert_array_equal(outputs[arm][np.argsort(order), 1:], calls[:, 1:])
                wall[arm] = round(time.perf_counter()-begin,3)
        suffix = "_sub" if scope == "sub" else ""
        np.savez_compressed(cache/f"{day}{suffix}_calls.npz", **outputs)
        stats[scope] = dict(measured=int(support.sum()), fallback=int((~support).sum()),
                            local_inference_seconds=wall)
    older = model.prior.get(HERE.parent/"candidate_background_control"/f"scan_{day}.json")
    model.prior.put(f"scan_{day}.json", dict(older, pulse_sequence_support=stats))


def run(data, deps, stage, folder=HERE, arms=ARMS,
        transform=ordered_inputs, norm_arm="mamba", *, updates=model.UPDATES):
    if deps:
        sys.path.insert(0, str(deps))
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model.SCORE.HERE = model.prior.HERE = folder
    if stage == "calibrate":
        lock = model.prior.get(HERE.parent/"dense_polar_channels"/"thresholds.json")
        cutoff = lock["locks"]["aligned"]["cal_recall80"]
        fit(data, cutoff, folder, arms, transform, norm_arm, updates=updates)
        nets = prepare_models(data/folder.name, arms)
        for day in model.prior.EARLY:
            replay(data, day, nets, folder, transform)
        model.SCORE.calibrate(data)
        return
    locks = folder/"thresholds.json"
    digest = hashlib.sha256(locks.read_bytes()).hexdigest()
    assert model.prior.get(locks)["ships"] == 88
    nets = prepare_models(data/folder.name, arms)
    for day in model.prior.LATER:
        replay(data, day, nets, folder, transform)
    model.SCORE.evaluate(data)
    assert hashlib.sha256(locks.read_bytes()).hexdigest() == digest
    new = model.prior.get(folder/"pooled.json")
    old = model.prior.get(HERE.parent/"west_range_doppler_joint"/"pooled.json")
    assert all(new[k]["models"]["ordinary"] == v["models"]["ordinary"] for k, v in old.items())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    cli.add_argument("--deps", type=Path)
    args = cli.parse_args()
    run(args.data, args.deps, args.stage)

