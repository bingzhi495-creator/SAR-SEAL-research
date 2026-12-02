"""Test whether reference-aware training weights help the native RD gate."""
import argparse
from collections import Counter
import importlib.util
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DATE_WEIGHTING = HERE.parent / "early_native_date_weighting"
sys.path.insert(0, str(DATE_WEIGHTING))
import geometry_difficulty as geometry

date_spec = importlib.util.spec_from_file_location("native_rd_date_weighting", DATE_WEIGHTING / "study.py")
dates = importlib.util.module_from_spec(date_spec)
date_spec.loader.exec_module(dates)

earlier = dates.earlier
native = dates.native
PERMUTATIONS = (271, 419, 619, 997)
NEW_GROUPS = ("negative_source", "negative_coast", "negative_source_and_coast",
              *(f"shuffled_source_{seed}" for seed in PERMUTATIONS))
GROUPS = ("combined", "equal_date_in_class", *NEW_GROUPS)
CONTROL_ARMS = ("rd", "legacy", "phase_july", "reverse_july", "phase_combined",
                "reverse_combined", "phase_equal_date_in_class", "reverse_equal_date_in_class")


def sources_and_coasts(data, project, banks):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project), str(project / "early_dual_inputs"), str(project / "power_rd_projection")]
    source = geometry.ordered_candidate_inputs(project)
    tags = {}
    for day in earlier.AUXILIARY:
        joined = geometry.geometry_and_source(data, project, day, source)
        features, labels = banks[day]
        np.testing.assert_array_equal(features, joined["contrasts"])
        np.testing.assert_array_equal(labels, joined["ships"])
        coast = joined["coast_km"][~labels]
        coastal_group = np.where(np.isfinite(coast), np.where(coast <= 2., "near", "offshore"), "unknown")
        tags[day] = joined["origins"][~labels], coastal_group
    return tags


def bounded_equal_adjustment(values):
    distinct, reverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if not len(values):
        return np.zeros(0), 0.
    full = len(values) / len(distinct) / counts[reverse]
    highest = float(full.max())
    blend = min(.5, 1. / (highest - 1.)) if highest > 1 else .5
    scaled = 1. + blend * (full - 1.)
    assert np.isclose(scaled.mean(), 1.) and (scaled > 0).all() and scaled.max() <= 2. + 1e-12
    return scaled, blend


def source_weights(base, banks, tags, choice):
    rows = []
    report = {}
    pos = 0
    random = np.random.default_rng(int(choice.rsplit("_", 1)[-1])) if choice.startswith("shuffled_") else None
    for day, (_, y) in banks.items():
        w = base[pos:pos + len(y)].copy()
        initial = w.copy()
        pos += len(y)
        if day in tags:
            origin, coast = tags[day]
            if random is not None:
                key = random.permutation(origin)
            elif choice == "negative_source":
                key = origin
            elif choice == "negative_coast":
                key = coast
            else:
                key = np.char.add(np.char.add(origin, "/"), coast)
            factor, blend = bounded_equal_adjustment(key)
            w[~y] *= factor
            report[day] = dict(groups=dict(Counter(key)), blend=float(blend),
                               max_relative=float(factor.max(initial=1.)),
                               effective_negative_n=float(factor.sum()**2 / np.dot(factor,factor))
                               if len(factor) else None)
        np.testing.assert_array_equal(w[y], initial[y])
        assert np.isclose(w[~y].sum(), initial[~y].sum())
        rows.append(w)
    assert pos == len(base)
    return np.concatenate(rows), report


def calibrate(data, project):
    scorer, old, route, _ = native.prepare(data, project)
    banks, _, _ = earlier.auxiliary_banks(data, route["wide"])
    tags = sources_and_coasts(data, project, banks)
    obs, july_y, _, _, _, _ = earlier.july_bank(data, project, scorer, old, route)
    banks[dates.OLD_DAY] = (obs, july_y)
    all_x, all_y = earlier.all_samples(banks)
    equal, mass = dates.balanced_weight(banks, tuple(banks))
    cutoff = native.phase.lock_cut(obs[july_y, 1])
    keep = int((obs[july_y, 1] >= cutoff).sum())
    assert (int(july_y.sum()), keep) == (48, 46)
    prior_cal = native.get(DATE_WEIGHTING / "calibration.json")
    models, details = {}, {}
    for group in ("july", *GROUPS):
        selection_x, selection_y = (obs, july_y) if group == "july" else (all_x, all_y)
        w = None
        report = {}
        if group == "equal_date_in_class":
            w = equal
        elif group in NEW_GROUPS:
            w, report = source_weights(equal, banks, tags, group)
        arm_report = {}
        for arm, cols in earlier.INPUTS.items():
            fit = earlier.pool.train_gate(selection_x[:, cols], selection_y, weights=w)
            values = earlier.pool.predict(obs[:, cols], fit)
            fit["cutoff"] = float(np.sort(values[july_y])[-keep])
            passed = values >= fit["cutoff"]
            assert int((passed & july_y).sum()) == keep
            arm_report[arm] = dict(direction=[int(np.sign(v)) for v in fit["params"][1:]],
                                   july_ship_kept=keep, july_negative_kept=int((passed & ~july_y).sum()),
                                   iterations=fit["iterations"])
            if group in ("july", "combined", "equal_date_in_class"):
                prior = prior_cal["fits"][group]["arms"][arm]
                assert (prior["directions"], prior["iterations"], prior["kept_explicit_nonship"]) == (
                    arm_report[arm]["direction"], arm_report[arm]["iterations"], arm_report[arm]["july_negative_kept"])
            models[f"{arm}_{group}"] = fit
        details[group] = dict(samples=earlier.label_count(selection_y), negative_strata=report, arms=arm_report)
    scratch = data / HERE.name
    scratch.mkdir(exist_ok=True)
    native.save(scratch / "private_fit.json", dict(route=route, legacy=cutoff, models=models))
    native.save(HERE / "calibration.json", dict(
        training=details, class_and_date_mass=mass, lock_ships=keep, permutations=PERMUTATIONS,
        source_is_provenance_not_physical_subtype=True, formal_confirmation_scored=False))
    print("Frozen controls and source-weighted gates", len(models), flush=True)


def bound_at_fixed_output():
    results = native.get(HERE / "results.json")
    settings = results["pooled"]["full"]["compact"]
    budget = settings["budget"]
    n = settings["ref_ships"]
    rows = {}
    for name, arm in settings["arms"].items():
        point = arm["fixed"]
        after = point["breakdown"].get("unmatched", 0) + point["breakdown"].get("duplicate", 0)
        assert after + point["breakdown"].get("explicit_nonship", 0) == point["fp"]
        rows[name] = dict(reference_ships_found=point["tp"], expected_reference_ships_for_80=math.ceil(.8*n),
                          explicit_nonships_assumed_removed=point["fp"]-after,
                          unmatched_and_duplicates_remaining=after,
                          remaining_above_area_budget=max(after-budget,0),
                          reference_precision_if_perfect_explicit_nonship_rejection=point["tp"]/(point["tp"]+after))
    native.save(HERE / "fixed_output_bound.json", dict(
        hypothetical_explicit_nonship_rejection_only=True, area_km2=settings["area_km2"],
        allowed_extra_alarms=budget, unmatched_status_requires_independent_review=True,
        arms=rows, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    if args.stage == "calibrate":
        calibrate(args.data, args.project)
    else:
        dates.evaluate(args.data, args.project, directory=HERE, groups=GROUPS,
                       reference=DATE_WEIGHTING / "results.json", controls=CONTROL_ARMS)
        bound_at_fixed_output()
