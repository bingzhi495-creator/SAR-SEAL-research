"""Read the entire centered native guard using parent SAFE valid samples."""
import argparse
from functools import cache
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_early_guard_expansion"))
from expansion import neighbors, recalibrate, fit_models, normalized, penalties, counts, FIT, STEPS, BATCH, SEEDS

METHODS = ("strict_chip", "parent_guard", "parent_score")
FILES = ("lock.json", "results.json", "common_half.json")


def complete_parent_rows(rr, cc, first, last):
    inside = (rr >= 0) & (rr < len(first))
    rows = np.clip(rr, 0, len(first) - 1)
    return inside & (first[rows] >= 0) & (cc >= first[rows]) & (cc <= last[rows])


def parent_aperture(geo, center, distance, pulses, bins):
    times = center[:, None] + np.arange(-pulses // 2, pulses // 2)
    ranges = distance[:, None] + np.arange(-(bins // 2), bins // 2 + 1)
    time_bounds = (times[:, 0] >= 0) & (times[:, -1] < geo.rc_height)
    range_bounds = (ranges[:, 0] >= 0) & (ranges[:, -1] < 512)
    checked = time_bounds & range_bounds
    positions = np.flatnonzero(checked)
    for start in range(0, len(positions), 32):
        q = positions[start:start + 32]
        row, col = geo.focused(times[q, :, None], ranges[q, None, :])
        rr = np.rint(row).astype(int) + geo.burst_row - 1
        cc = np.rint(col).astype(int) + geo.first_sample - 1
        checked[q] = complete_parent_rows(rr, cc, geo.first_valid, geo.last_valid).all(axis=(1, 2))
    return times, ranges, time_bounds, range_bounds, checked


def readings(guard, r, project, data, day, calls):
    original = guard["measure"](r, project, data, day, calls)
    missing = ~np.isfinite(original).all(axis=1)
    parent = original.copy()
    if missing.any():
        xy, lon, lat, zone = guard["ground_positions"](r, project, data, day, calls[missing, 1:].astype(int))
        parent[missing] = guard["measure_at"](r, guard["BASE"].source_dir(project, day), day,
                                             xy, lon, lat, zone, aperture=parent_aperture)
    return original, parent


def fit(guard, r, project, data):
    groups = []
    cohorts = {}
    for day in FIT:
        bank = r.engine.open_bank(data, project, day, "train")
        cal = r.engine.original(data, day, "full")
        assert not set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:]))
        rows, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        accepted = (roles > 0) & (bank.calls[rows, 0] >= r.CUT)
        calls, y = bank.calls[rows[accepted]], roles[accepted] == 2
        paired = readings(guard, r, project, data, day, calls)
        groups.append((calls, y, day, paired))
        old, new = (np.isfinite(q).all(axis=1) for q in paired)
        assert not (old & ~new).any()
        cohorts[day] = dict(known=counts(y), strict=counts(y[old]), parent=counts(y[new]),
                            added=counts(y[new & ~old]))
    return groups, cohorts


def fit_version(cohorts, view, arm_names):
    x, labels, dates = [], [], []
    for calls, y, day, paired in cohorts:
        f = paired[view]
        good = np.isfinite(f).all(axis=1)
        x.append(np.column_stack((calls[good, 0], f[good])))
        labels.append(y[good])
        dates.append(np.full(good.sum(), day))
    x, y, days = np.vstack(x), np.concatenate(labels), np.concatenate(dates)
    lo, center, hi = np.quantile(x, [.25, .5, .75], axis=0)
    spread = np.maximum(hi - lo, .125)
    data = normalized(x, center, spread)
    heads = fit_models(data, y, days, np.zeros(len(y), bool), arms=arm_names)
    return heads, center, spread, len(y)


def experiment(project, data, destination):
    def followup(r, cfar, early, late_frames, cut, support, _inherited, output):
        guard = runpy.run_path(str(PUBLIC / "west_short_vh_guard_iq_prediction/guard_iq.py"))
        train, receipts = fit(guard, r, project, data)
        strict = fit_version(train, 0, {"strict_chip": ("july_only", "real")})
        parent = fit_version(train, 1, {"parent_guard": ("july_only", "real"), "parent_score": ("july_only", "score")})
        heads_by_mask = (strict, parent)
        def apply(frames):
            new_frames = {}
            for day, (graph, sources, _) in frames.items():
                original = r.engine.original(data, day, "full")
                base = sources["stacked"]
                np.testing.assert_array_equal(original[:, 1:], base[:, 1:])
                high = (original[:, 0] >= r.CUT) & (base[:, 0] >= cut)
                calls = original[high]
                paired = readings(guard, r, project, data, day, calls)
                readings_support = [np.isfinite(f).all(axis=1) for f in paired]
                new_roles = [graph.neighbors[graph.order[tuple(row[1:])]]
                             for row in calls[readings_support[1] & ~readings_support[0]]]
                support[day].update(strict=int(readings_support[0].sum()), parent=int(readings_support[1].sum()),
                     parent_new_explicit_nonships=sum(1 for ships, other in new_roles if not ships and other == "explicit_nonship"))
                scores = {}
                for f, good, (branches, center, spread, _) in zip(paired, readings_support, heads_by_mask, strict=True):
                    position = np.flatnonzero(high)[good]
                    inputs = normalized(np.column_stack((calls[good, 0], f[good])), center, spread)
                    for name, (model, _, _) in branches.items():
                        p = np.zeros(len(original))
                        p[position] = penalties(inputs, model, name == "parent_score")
                        scores[name] = p
                new_frames[day] = (graph, sources, scores)
                print(day, support[day], flush=True)
            return new_frames

        @cache
        def late():
            return apply(late_frames())

        receipt = dict(training_cohorts=receipts, updates_per_seed=STEPS, batch=BATCH, seeds=SEEDS,
                       slots_per_seed=STEPS * BATCH, models={name:dict(fit_count=n,
                           parameters=sum(p.numel() for p in members[0].parameters()),
                           losses=losses, sample_slots_by_day=samples)
                           for arms, _, _, n in heads_by_mask for name, (members, losses, samples) in arms.items()})
        recalibrate.study(r, cfar, apply(early), late, cut, support, receipt, output, methods=METHODS,
                          widths=(0., .0625, .125, .25, .5, 1., 2.), protocol=HERE / "PROTOCOL_ZH.md")
        area, n = r.engine.SCOPES["full"]
        report = {}
        for name in ("baseline", *METHODS):
            width = 0. if name == "baseline" else .5
            rank, _ = recalibrate.confirm.ranked(r, late(), "stacked", name, width, cut)
            _, same = cfar.prefix_metrics(rank, ceil(.8 * n))
            snap = r.engine.earlier_score.snapshot
            report[name] = dict(original_final_cut=snap(rank, cut, n, area),
                                same_132_retrospective=snap(rank, same, n, area))
        r.engine.save(output / "common_half.json", {"methods": report, "formal_confirmation_scored": False})

    neighbors.run(project, data, destination, calibrate_followup=followup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not a.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Existing parent-mask study")
    with TemporaryDirectory(prefix="vh_safe_parent_", dir=a.data) as t:
        work = Path(t)
        experiment(a.project, a.data, work)
        if a.verify:
            matching = {}
            for name in FILES:
                raw = (work / name).read_bytes()
                if raw != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
                matching[name] = sha256(raw).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(matching, indent=2) + "\n", encoding="utf8")
        else:
            for name in FILES:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
