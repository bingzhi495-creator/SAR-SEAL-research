"""Replay equal-budget heads using complex autocorrelation phase closure."""
import argparse
from functools import cache
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
for folder in ("west_rd_cutoff_training_300", "west_rd_nonship_recalibration",
               "west_short_vh_guard_iq_prediction"):
    sys.path.insert(0, str(PUBLIC / folder))
import guard_iq as guard
import recalibrate
import train_cutoff as base


ARMS = ("amplitude_only", "different_half", "same_half")
FILES = ("lock.json", "results.json")
HALF = 32
MIDPOINTS = np.arange(3, 29)
HALF_LAGS = (1, 2, 3)
NEW_FEATURES = 11


def correlations(samples):
    terms = []
    for lag in HALF_LAGS:
        left, right = samples[:, :, MIDPOINTS - lag], samples[:, :, MIDPOINTS + lag]
        n = (left.conj() * right).sum(axis=(2, 3))
        d = np.sqrt((abs(left)**2).sum(axis=(2, 3)) * (abs(right)**2).sum(axis=(2, 3)))
        terms.append(np.divide(n, d, out=np.zeros_like(n), where=d > 0))
    return np.stack(terms, axis=-1)


def closure(rho):
    pair = rho[..., 0] * rho[..., 1]
    longer = rho[..., 2]
    rotated = longer[:, ::-1]
    unit = np.divide(rotated, abs(rotated), out=np.zeros_like(rotated), where=abs(rotated) > 0)
    same_half = np.real(pair * longer.conj()).mean(axis=1)
    different_half = np.real(pair * unit.conj() * abs(longer)).mean(axis=1)
    return same_half, different_half


def measure(windows):
    samples = np.asarray(windows, dtype=np.complex128).reshape(len(windows), 2, HALF, 17)
    core, outer = samples[..., 7:10], samples[..., guard.SIDES]
    contrast = np.tanh(np.log((abs(core)**2).mean(axis=(1, 2, 3))
                              / (abs(outer)**2).mean(axis=(1, 2, 3))) / 4)
    short_rho, guard_rho = correlations(core), correlations(outer)
    c_same, c_different = closure(short_rho)
    g_same, g_different = closure(guard_rho)
    values = np.column_stack((contrast, abs(short_rho).mean(axis=1), abs(guard_rho).mean(axis=1),
                              c_same, g_same, c_different, g_different))
    assert np.isfinite(values).all()
    return values


def read_observations(r, project, data, day, calls):
    if not len(calls):
        return np.empty((0, NEW_FEATURES))
    xyz, lon, lat, zone = guard.ground_positions(r, project, data, day, calls[:, 1:].astype(int))
    room_best = np.full(len(calls), -np.inf)
    out = np.full((len(calls), NEW_FEATURES), np.nan)
    src = guard.BASE.source_dir(project, day)
    for raw, geo, ix, row, center, col in guard.chip_centers(r, src, day, xyz, lon, lat, zone):
        valid = geo.valid(center, col)
        ix, row, center, col = ix[valid], row[valid], center[valid], col[valid]
        time_idx, range_idx, _, _, supported = guard.window_parts(geo, center, col, 64, 17)
        room = np.minimum.reduce((row, 511 - row, center - HALF, len(raw) - center - HALF,
                                   col - 8, 503 - col))
        keep = np.flatnonzero(supported & (room > room_best[ix]))
        for start in range(0, len(keep), 64):
            rows = keep[start:start + 64]
            raw_window = raw[time_idx[rows, :, None], range_idx[rows, None, :]]
            short = raw_window[..., 7:10].reshape(len(rows), 2, HALF, 3)
            sides = raw_window[..., guard.SIDES].reshape(len(rows), 2, HALF, len(guard.SIDES))
            good = (np.isfinite(raw_window).all(axis=(1, 2))
                    & np.any(short != 0, axis=(2, 3)).all(axis=1)
                    & np.any(sides != 0, axis=(2, 3)).all(axis=1))
            which = ix[rows[good]]
            if len(which):
                out[which] = measure(raw_window[good])
                room_best[which] = room[rows[good]]
    return out


def check_measurement():
    time = np.arange(HALF)
    early = np.exp(.31j * time)
    late = np.exp(.62j * time)
    z = np.broadcast_to(np.r_[early, late][None, :, None], (1, 64, 17)).copy()
    result = measure(z)
    np.testing.assert_allclose(result[0, 1:9], 1., atol=1e-14)
    np.testing.assert_allclose(result[0, 9:], np.cos(6 * (.62 - .31)), atol=1e-14)
    np.testing.assert_allclose(measure(z * (3 + 4j)), result, atol=1e-14)
    np.testing.assert_allclose(measure(np.roll(z, HALF, axis=1)), result, atol=1e-14)
    rng = np.random.default_rng(126)
    x = rng.normal(size=(4, 2, HALF, 5)) + 1j * rng.normal(size=(4, 2, HALF, 5))
    checked = correlations(x)
    for row in range(4):
        for half in range(2):
            for k, lag in enumerate(HALF_LAGS):
                left, right = x[row, half, MIDPOINTS-lag], x[row, half, MIDPOINTS+lag]
                check = np.vdot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))
                np.testing.assert_allclose(check, checked[row, half, k], atol=1e-14)


def design(x, arm):
    common = x[:, :-4]
    if arm == "amplitude_only":
        phase = np.zeros((len(x), 2), dtype=x.dtype)
    elif arm == "same_half":
        phase = x[:, -4:-2]
    else:
        phase = x[:, -2:]
    return np.column_stack((common, phase))


def fit(x, _margin, labels, *, exposure_rounds):
    physical = x[:, -NEW_FEATURES:]
    admitted = np.isfinite(physical).all(axis=1)
    x, physical, labels = x[admitted], physical[admitted], labels[admitted]
    assert exposure_rounds == 300 and min(labels.sum(), (~labels).sum()) >= 20
    target = torch.from_numpy(labels.astype(np.float32))
    samples = {arm: torch.from_numpy(design(x, arm)) for arm in ARMS}
    steps = ceil(exposure_rounds * len(labels) / base.BATCH)
    fitted, last_loss = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    for seed in base.SEEDS:
        batches = base.balanced_batches(labels, seed, steps, base.BATCH)
        for arm, axes in samples.items():
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(axes.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            optimizer = torch.optim.AdamW(head.parameters(), lr=base.LR, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps-1, eta_min=base.LR*.01)
            for step, rows in enumerate(batches, 1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(head(axes[rows]).squeeze(1), target[rows])
                loss.backward()
                optimizer.step()
                if step < steps:
                    schedule.step()
            fitted[arm].append(head.eval())
            last_loss[arm].append(float(loss.detach()))
    medians = {role: np.median(physical[mask], axis=0).tolist()
               for role, mask in (("ship", labels), ("explicit_nonship", ~labels))}
    receipt = dict(fit_ships=int(labels.sum()), fit_explicit_nonship=int((~labels).sum()),
                   fit_candidate_physics_medians=medians, updates=steps, sample_slots=steps*base.BATCH,
                   equivalent_exposures=steps*base.BATCH/len(labels), batch_size=base.BATCH,
                   last_batch_losses=last_loss, parameters=sum(p.numel() for p in head.parameters()),
                   final_lr=optimizer.param_groups[0]["lr"])
    print(f"Trained {len(ARMS)} matched arms, {steps} updates each seed on {len(labels)} objects.", flush=True)
    return {arm: (arm, models) for arm, models in fitted.items()}, receipt


@torch.inference_mode()
def score(x, trained, _control):
    active = np.isfinite(x[:, -NEW_FEATURES:]).all(axis=1)
    z = np.zeros(len(x))
    if active.any():
        arm, models = trained
        features = torch.from_numpy(design(x[active], arm))
        z[active] = torch.cat([torch.sigmoid(-m(features)) for m in models], dim=1).mean(dim=1).numpy()
    return z


def write(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def run(project, data, output):
    coverage = {}
    active_banks = {}
    default_detector, default_input = base.detector_inputs, base.input_matrix
    cut = base.read(base.neighbors.CONFIRM / "lock.json")["bases"]["local"]["frozen_threshold"]

    def detector(r, local, data, project, day, scope, *args):
        raw, bank, demoted, ready = default_detector(r, local, data, project, day, scope, *args)
        active = ready & (demoted[:, 0] >= cut)
        raw_features = read_observations(r, project, data, day, bank.calls[active])
        features = np.full((len(bank.calls), NEW_FEATURES), np.nan, dtype=np.float32)
        features[active] = raw_features
        active_banks[id(bank)] = features
        covered = int(np.isfinite(raw_features).all(axis=1).sum())
        coverage[f"{day}_{scope}"] = dict(old_support_high=int(active.sum()), new_support_high=covered)
        print(day, scope, coverage[f"{day}_{scope}"], flush=True)
        return raw, bank, demoted, ready

    def input_matrix(raw, bank, demoted, threshold, core, local_center, local_spread):
        assert cut == threshold
        ordinary = default_input(raw, bank, demoted, threshold, core, local_center, local_spread)
        return np.column_stack((ordinary, active_banks.pop(id(bank))))

    def report(r, cfar, early, late, threshold, support, training, destination):
        assert not active_banks
        training["short_waveform_early_coverage"] = coverage.copy()
        late = cache(late)
        recalibrate.study(r, cfar, early, late, threshold, support, training, destination,
                          methods=ARMS, widths=base.WIDTHS, protocol=HERE / "PROTOCOL_ZH.md")
        file = destination / "results.json"
        output_record = json.loads(file.read_text(encoding="utf8"))
        output_record["short_waveform_coverage"] = coverage
        area, n = r.engine.SCOPES["full"]
        s = r.engine.earlier_score
        output_record["fixed_half_deduction"] = {}
        for arm in ARMS:
            ranked, _ = recalibrate.confirm.ranked(r, late(), "stacked", arm, .5, threshold)
            diagnostic = cfar.prefix_metrics(ranked, ceil(.8*n))[1]
            output_record["fixed_half_deduction"][arm] = dict(
                inherited=s.snapshot(ranked, threshold, n, area),
                retrospective_same132=s.snapshot(ranked, diagnostic, n, area))
        write(file, output_record)

    check_measurement()
    with patch.multiple(base, ARMS=ARMS, detector_inputs=detector, input_matrix=input_matrix,
                        fit_students=fit, score=score):
        base.run(project, data, output, followup=report, exposure_rounds=300)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Anonymous lag-phase results already exist.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_lag_phase_", dir=args.data) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        if args.verify:
            digests = {}
            for name in FILES:
                value = (output / name).read_bytes()
                if value != (HERE / name).read_bytes():
                    raise ValueError(f"Repeat differs in {name}.")
                digests[name] = sha256(value).hexdigest()
            write(HERE / "verification.json", dict(byte_exact=digests, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)


if __name__ == "__main__":
    main()
