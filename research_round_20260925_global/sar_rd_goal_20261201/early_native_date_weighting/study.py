"""Refit native RD gates with acquisition-level supervision controls."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "early_native_candidate_pool"
sys.path.insert(0, str(PREVIOUS))
import compare_early as earlier

native = earlier.native
OLD_DAY = earlier.REFERENCE_DAY
LEAVE_OUT = tuple(f"without_{day}" for day in earlier.AUXILIARY)
FIXED_SCALE = "without_20200514_fixed_scale"
NEW_GROUPS = (*LEAVE_OUT, FIXED_SCALE, "equal_date_in_class", "equal_two_class_dates", "matched_pair_dates")
GROUPS = ("combined", *NEW_GROUPS)
LOCK = HERE / "calibration.json"


def balanced_weight(banks, selected):
    tags = [banks[day][1] for day in selected]
    availability = {label: sum(bool((y == label).any()) for y in tags) for label in (False, True)}
    pieces = []
    date_mass = {}
    for day, y in zip(selected, tags, strict=True):
        weights = np.zeros(len(y))
        class_mass = {}
        for label, field in ((True, "ship"), (False, "explicit_nonship")):
            included = y == label
            if included.any():
                weights[included] = .5 / availability[label] / included.sum()
            class_mass[field] = float(weights[included].sum())
        pieces.append(weights)
        date_mass[day] = class_mass
    joined = np.concatenate(pieces)
    return joined, date_mass


def matched_pairs(banks, candidate_meta):
    sizes = {}
    matches = []
    position = 0
    for date, (_, y) in banks.items():
        score, nominal = candidate_meta[date]
        roles = np.where(y, "tp", "explicit_nonship")
        pairs = native.phase.pairs(roles, np.ones(len(y), dtype=bool), nominal.astype(int), score)
        assert len(np.unique(pairs)) == pairs.size
        assert (nominal[pairs[:, 0]] == nominal[pairs[:, 1]]).all()
        sizes[date] = len(pairs)
        matches.append(pairs + position)
        position += len(y)
    counts = [count for count in sizes.values() if count]
    half = np.concatenate([np.full(count, .5 / len(counts) / count) for count in counts])
    return np.concatenate(matches), np.tile(half, 2), sizes


def calibrate(data, project):
    scorer, old, route, _ = native.prepare(data, project)
    aux, _, metadata = earlier.auxiliary_banks(data, route["wide"])
    obs, tags, _, rd, nominal, _ = earlier.july_bank(data, project, scorer, old, route)
    banks = {**aux, OLD_DAY: (obs, tags)}
    metadata[OLD_DAY] = rd, nominal
    previous = native.get(PREVIOUS / "compare_calibration.json")
    legacy = native.phase.lock_cut(obs[tags, 1])
    retained = int((obs[tags, 1] >= legacy).sum())
    assert retained == 46 and tags.sum() == 48
    full_x, full_y = earlier.all_samples(banks)
    same_date_pairs, pair_weights, pair_counts = matched_pairs(banks, metadata)
    cohorts = {"july": (OLD_DAY,), "combined": tuple(banks)}
    cohorts.update({f"without_{excluded}": tuple(day for day in banks if day != excluded)
                    for excluded in earlier.AUXILIARY})
    cohorts[FIXED_SCALE] = cohorts["without_20200514"]
    cohorts["equal_date_in_class"] = tuple(banks)
    cohorts["equal_two_class_dates"] = tuple(day for day, (_, y) in banks.items() if y.any() and not y.all())
    cohorts["matched_pair_dates"] = tuple(banks)
    models, diagnostics = {}, {}
    for group, dates in cohorts.items():
        source = {day: banks[day] for day in dates}
        x, y = earlier.all_samples(source)
        arm_data = {}
        fit_options = {}
        record = dict(by_date=earlier.labels_by_date(source), cases=earlier.label_count(y), arms=arm_data)
        if group.startswith("equal_"):
            fit_options["weights"], record["date_class_mass"] = balanced_weight(banks, dates)
        if group == "matched_pair_dates":
            fit_options.update(weights=pair_weights, pairs=same_date_pairs)
            record["pair_counts_by_date"] = pair_counts
            assert len(x) == len(full_x) and np.array_equal(y, full_y)
        for arm, cols in earlier.INPUTS.items():
            options = dict(fit_options)
            if group.startswith("equal_") or group == FIXED_SCALE:
                options["scale_reference"] = full_x[:, cols]
            gate = earlier.pool.train_gate(x[:, cols], y, **options)
            value = earlier.pool.predict(obs[:, cols], gate)
            gate["cutoff"] = float(np.sort(value[tags])[-retained])
            accepted = value >= gate["cutoff"]
            item = dict(kept_ship=int((accepted & tags).sum()), kept_explicit_nonship=int((accepted & ~tags).sum()),
                        directions=[int(np.sign(w)) for w in gate["params"][1:]], iterations=gate["iterations"])
            assert item["kept_ship"] == retained
            if group in ("july", "combined"):
                baseline = previous["pools"][group]["arms"][arm]
                assert (item["directions"], item["iterations"], item["kept_explicit_nonship"]) == (
                    baseline["coefficient_direction"], baseline["iterations"],
                    baseline["july_reference_explicit_nonship_kept"])
            arm_data[arm] = item
            models[f"{arm}_{group}"] = gate
        diagnostics[group] = record
    scratch = data / HERE.name
    scratch.mkdir(exist_ok=True)
    native.save(scratch / "private_fit.json", dict(route=route, legacy=legacy, models=models))
    native.save(LOCK, dict(locks_selected_on=OLD_DAY, original_known_ships=int(tags.sum()),
                          target_ship_retained=retained, fits=diagnostics, formal_confirmation_scored=False))
    print({group: values["arms"]["phase"]["directions"] for group, values in diagnostics.items()}, flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(data, project, *, directory=HERE, groups=GROUPS, reference=None,
             controls=("rd", "legacy", "phase_july", "reverse_july", "phase_combined", "reverse_combined")):
    scorer, _, route, _ = native.prepare(data, project)
    lock = directory / "calibration.json"
    fit = data / directory.name / "private_fit.json"
    stamps = (digest(lock), digest(fit))
    state = native.get(fit)
    prior = native.get(PREVIOUS / "compare_results.json" if reference is None else reference)
    assert state["route"] == route
    records = defaultdict(dict)
    known = defaultdict(lambda: defaultdict(list))
    reports = {}
    for day in native.DAYS:
        reports[day] = {}
        for scope, values in native.mask_banks(day, data):
            entry = native.raw_entry(day, values, route, True)
            rows, checks, identities = earlier.compare_pools(scorer, entry, route, state, groups)
            for group in route:
                previous = prior["daily"][day][scope][group]
                for model in controls:
                    assert checks[group]["all_at_fixed_lock"][model] == previous["all_at_fixed_lock"][model]
                    assert checks[group]["diagnostics"][model] == previous["diagnostics"][model]
                known[scope][group].append(identities[group])
            records[scope][day] = rows
            reports[day][scope] = checks
        print(day, "replayed", flush=True)
    pooled = earlier.pool_historical(scorer, records, known, reports)
    assert set(reports) == set(native.DAYS)
    assert (digest(lock), digest(fit)) == stamps
    result = dict(calibration_sha256=stamps[0], early_calibration_locked=True,
                  prior_controls_equivalent_per_date_scope=True, pooled=pooled, daily=reports,
                  formal_confirmation_scored=False)
    (directory / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    (calibrate if args.stage == "calibrate" else evaluate)(args.data, args.project)
