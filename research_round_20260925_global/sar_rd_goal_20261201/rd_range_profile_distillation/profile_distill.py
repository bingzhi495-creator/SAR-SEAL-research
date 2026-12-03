"""Test paired focused-SAR range-profile supervision under known native-RD shifts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parent / "native_rd_parent_teacher"
sys.path.insert(0, str(PAIRED))
from models import shuffled_indices
from train import cohort_metadata, configure_torch, read_prefix

PULSES, WIDTH, FULL_WIDTH = 128, 17, 33
STARTS = np.arange(WIDTH)
TRUTH = FULL_WIDTH // 2 - STARTS
DOSES = TRUTH - WIDTH // 2
NAMES = ("rd_hard", "rd_true_focused", "rd_shuffled_focused", "rd_pool3_peak", "center")
SEEDS = (11, 29, 47)
STEPS = 180
BATCH = 24
HEAD_RADIUS = 2
BOOTSTRAP_SEED = 4873
REPLICATES = 2000
FIT_DAYS = ("20200407", "20200421", "20200511", "20200514", "20200630")
HELD_DAYS = ("20200719", "20200724", "20200824", "20200910")


class RangeHead(nn.Module):
    """A short range convolution shared by every column in the input window."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(3, 16, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv1d(16, 16, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )

    def forward(self, view):
        return self.layers(view).squeeze(1)


def linear_view(view):
    if view.ndim != 3 or view.shape[1:] != (PULSES, FULL_WIDTH):
        raise ValueError("expected paired normalized 128-by-33 windows")
    if not np.isfinite(view).all() or np.any(np.abs(view) > 1):
        raise ValueError("invalid source relative power")
    return np.power(10.0, view.astype(np.float64) * 2.4)


def range_inputs(view):
    power = linear_view(view)
    doppler_pool = (np.roll(power, 1, axis=1) + power + np.roll(power, -1, axis=1)) / 3
    paired_profiles = np.stack((power.max(1), power.mean(1), doppler_pool.max(1)), axis=1)
    x = np.empty((len(view), WIDTH, 3, WIDTH), dtype=np.float32)
    pooled = np.empty((len(view), WIDTH), dtype=int)
    for start in STARTS:
        take = slice(start, start + WIDTH)
        obs = paired_profiles[:, :, take]
        background = obs[:, 1].mean(axis=1, keepdims=True)
        x[:, start] = np.clip(10 * np.log10(obs / background[:, None]), -24, 24) / 24
        local = np.pad(doppler_pool[:, :, take], ((0, 0), (0, 0), (1, 1)), mode="edge")
        power3 = (local[:, :, :-2] + local[:, :, 1:-1] + local[:, :, 2:]) / 3
        by_column = power3.max(axis=1)
        tied = np.isclose(by_column, by_column.max(axis=1, keepdims=True), rtol=1e-12, atol=0)
        pooled[:, start] = np.where(tied, obs[:, 2], -np.inf).argmax(axis=1)
    return x, pooled


def soft_targets(focused):
    p = linear_view(focused)[:, 56:72].mean(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(p, WIDTH, axis=1)
    background = np.quantile(windows, .25, axis=-1, keepdims=True)
    emission = np.sqrt(np.maximum(windows - background, 0))
    total = emission.sum(axis=-1, keepdims=True)
    return np.divide(emission, total, out=np.full_like(emission, 1 / WIDTH), where=total > 0).astype(np.float32)


def hard_targets():
    distance = STARTS[None, :] - TRUTH[:, None]
    gaussian = np.exp(-0.5 * (distance / 1.5) ** 2)
    return (gaussian / gaussian.sum(axis=1, keepdims=True)).astype(np.float32)


def read_fit(cohort):
    rows, n_fit = cohort_metadata(cohort)
    num = len(rows["day"])
    with zipfile.ZipFile(cohort) as archive:
        fit_y = read_prefix(archive, "y", total_n=num, take_n=n_fit, tail_shape=(), dtype=np.dtype("<i4"))
        ship = fit_y == 1
        d = rows["day"][:n_fit][ship]
        if len(d) != 93 or tuple(np.unique(d)) != FIT_DAYS or not np.isin(fit_y, (0, 1)).all():
            raise ValueError("registered ordinary fit membership changed")
        views = [read_prefix(archive, name, total_n=num, take_n=n_fit, tail_shape=(PULSES, FULL_WIDTH),
                             dtype=np.dtype("<f4"))[ship] for name in ("rd", "focused")]
    return *views, d


def read_held(cohort):
    with np.load(cohort, allow_pickle=False) as a:
        use = (a["split"] == "held") & (a["y"] == 1)
        d, rd = a["day"][use], a["rd"][use]
    if len(d) != 119 or tuple(np.unique(d)) != HELD_DAYS:
        raise ValueError("registered ordinary held membership changed")
    return rd, d


def batch_indices(size, seed):
    """Each repeated set of 17 visits to a ship uses all registered shifts."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 72]))
    objects = rng.integers(size, size=STEPS * BATCH)
    offsets = np.empty_like(objects)
    for ship in range(size):
        ix = np.flatnonzero(objects == ship)
        assigned = np.concatenate([rng.permutation(WIDTH) for _ in range(len(ix) // WIDTH + 1)])
        offsets[ix] = assigned[:len(ix)]
    return objects.reshape(STEPS, BATCH), offsets.reshape(STEPS, BATCH)


def train_head(x, target, batches, seed):
    torch.manual_seed(seed)
    net = RangeHead()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    for objects, starts in zip(*batches, strict=True):
        opt.zero_grad(set_to_none=True)
        pred = F.log_softmax(net(x[objects, starts]), dim=1)
        loss = -(target[objects, starts] * pred).sum(dim=1).mean()
        loss.backward()
        opt.step()
    return net.eval()


def model_digest(net):
    h = sha256()
    for key, value in net.state_dict().items():
        h.update(key.encode("ascii"))
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def fit_all(cohort):
    rd, focused, group = read_fit(cohort)
    x = torch.from_numpy(range_inputs(rd)[0])
    y = np.broadcast_to(hard_targets(), (len(rd), WIDTH, WIDTH))
    profiles = soft_targets(focused)
    methods = {name: [] for name in NAMES[:3]}
    for seed in SEEDS:
        donor = shuffled_indices(group, seed=seed)
        np.testing.assert_array_equal(group, group[donor])
        if np.any(donor == np.arange(len(group))):
            raise ValueError("each fit ship must have a distinct same-parent donor")
        batches = batch_indices(len(rd), seed)
        labels = (y.copy(), .5 * (y + profiles), .5 * (y + profiles[donor]))
        for key, target in zip(methods, labels, strict=True):
            methods[key].append(train_head(x, torch.from_numpy(target), batches, seed))
        print(f"Completed all three arms, seed {seed}", flush=True)
    fit_teacher_modes = profiles.argmax(axis=2)
    meta = {"fit_ships": len(group), "fit_by_acquisition": {d: int(sum(group == d)) for d in FIT_DAYS},
            "fit_focused_profile_mode_abs_cols": float(np.mean(np.abs(fit_teacher_modes - TRUTH))),
            "fit_focused_profile_mode_within2": float(np.mean(np.abs(fit_teacher_modes - TRUTH) <= 2)),
            "fit_teacher_donors_all_within_parent_and_distinct": True}
    return methods, meta


@torch.inference_mode()
def logit_views(model, x):
    n = len(x)
    flat = x.reshape(-1, 3, WIDTH)
    return torch.cat([model(block) for block in flat.split(128)]).numpy().reshape(n, WIDTH, WIDTH)


def metric(error):
    absolute = np.abs(error)
    return dict(effective_windows=int(absolute.size), median_abs_cols=float(np.median(absolute)),
                mean_abs_cols=float(absolute.mean()), within2=float(np.mean(absolute <= 2)),
                within1=float(np.mean(absolute <= 1)), mean_signed_cols=float(np.mean(error)),
                p90_abs_cols=float(np.quantile(absolute, .9)))


def by_cut(error, days):
    data = {"overall": metric(error),
            "by_parent": {d: metric(error[days == d]) for d in HELD_DAYS},
            "by_abs_shift": {str(d): metric(error[:, np.abs(DOSES) == d]) for d in range(9)},
            "by_signed_shift": {str(d): metric(error[:, DOSES == d]) for d in range(-8, 9)}}
    return data


def pair_uncertainty(errors, days):
    """Use vessel blocks nested within sampled acquisition blocks."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strata = [np.flatnonzero(days == d) for d in HELD_DAYS]
    samples = []
    parent_picks = rng.integers(len(strata), size=(REPLICATES, len(strata)))
    for groups in parent_picks:
        samples.append(np.concatenate([rng.choice(strata[i], size=len(strata[i]), replace=True) for i in groups]))
    true = errors["rd_true_focused"]
    out = {}
    for arm in ("rd_hard", "rd_shuffled_focused", "rd_pool3_peak"):
        base = errors[arm]
        diffs = np.asarray([
            (np.mean(np.abs(true[ix])) - np.mean(np.abs(base[ix])),
             np.mean(np.abs(true[ix]) <= 2) - np.mean(np.abs(base[ix]) <= 2))
            for ix in samples
        ])
        out[arm] = {"mean_abs_delta_cols": float(np.abs(true).mean() - np.abs(base).mean()),
                    "within2_delta": float(np.mean(np.abs(true) <= 2) - np.mean(np.abs(base) <= 2)),
                    "mean_abs_cols_delta_percentile_95": np.quantile(diffs[:, 0], [.025, .975]).tolist(),
                    "within2_delta_percentile_95": np.quantile(diffs[:, 1], [.025, .975]).tolist()}
    return out


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def execute(cohort, folder):
    heads, fitting = fit_all(cohort)
    source_hashes = {name: digest(path) for name, path in {
        "protocol": HERE / "PROTOCOL_ZH.md", "runner": Path(__file__),
        "same_group_permutation": PAIRED / "models.py", "fit_prefix_reader": PAIRED / "train.py"}.items()}
    lock = folder / "lock.json"
    write_json(lock, {"sha256": source_hashes, "fit": fitting, "seeds": SEEDS, "steps_per_seed_arm": STEPS,
        "batch": BATCH, "optimizer": {"name": "AdamW", "learning_rate": .002, "weight_decay": .01},
        "hard_sigma_cols": 1.5, "focused_soft_weight": .5,
        "parameter_count": sum(p.numel() for p in heads[NAMES[0]][0].parameters()),
        "model_parameter_sha256": {method: [model_digest(head) for head in models] for method, models in heads.items()},
        "calibration_or_held_inputs_materialized_before_lock": False, "weight_files_written": False})
    locked_digest = digest(lock)
    print(f"Frozen fit and protocol {locked_digest}", flush=True)

    held, groups = read_held(cohort)
    f, pooled = range_inputs(held)
    x = torch.from_numpy(f)
    determ = {"rd_pool3_peak": pooled, "center": np.full_like(pooled, WIDTH // 2)}
    summaries, errors = {}, {}
    for key, models in heads.items():
        logits = np.stack([logit_views(head, x) for head in models])
        error = logits.mean(axis=0).argmax(axis=-1) - TRUTH
        errors[key] = error
        summaries[key] = by_cut(error, groups)
        summaries[key]["by_seed"] = {str(seed): metric(a.argmax(axis=-1) - TRUTH)
                                     for seed, a in zip(SEEDS, logits, strict=True)}
    for key, prediction in determ.items():
        errors[key] = prediction - TRUTH
        summaries[key] = by_cut(errors[key], groups)
    if digest(lock) != locked_digest:
        raise ValueError("lock changed while evaluating the held acquisitions")
    write_json(folder / "results.json", {
        "fit_lock_sha256": locked_digest, "held_ships": len(held),
        "held_by_acquisition": {d: int(sum(groups == d)) for d in HELD_DAYS},
        "shifts_per_ship": len(DOSES), "artificial_bounds_cols": [int(DOSES.min()), int(DOSES.max())],
        "bootstrap": {"root_seed": BOOTSTRAP_SEED, "repeats": REPLICATES, "unit": "acquisition then vessel"},
        "paired_teacher_vs_controls": pair_uncertainty(errors, groups), "arms": summaries,
        "held_focused_used": False, "formal_or_scene_detection_scored": False,
        "per_ship_score_or_image_output_written": False})
    for key, arm in summaries.items():
        print(key, arm["overall"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    configure_torch()
    if args.verify:
        with TemporaryDirectory(prefix="range_profile_replay_") as scratch:
            root = Path(scratch)
            execute(args.cohort, root)
            names = ("lock.json", "results.json")
            assert all((root / n).read_bytes() == (HERE / n).read_bytes() for n in names)
            write_json(HERE / "verification.json", {"byte_exact": True, "sha256": {n: digest(root / n) for n in names}})
    else:
        assert not (HERE / "lock.json").exists()
        execute(args.cohort, HERE)


if __name__ == "__main__":
    main()
