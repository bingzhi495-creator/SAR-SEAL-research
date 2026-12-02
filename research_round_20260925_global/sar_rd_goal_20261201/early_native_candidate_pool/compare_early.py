"""Compare auxiliary early-pass labels on fixed native RD proposals."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = importlib.util.spec_from_file_location(
    "early_coherent_pool_trial", PUBLIC / "west_early_coherent_pool" / "experiment.py")
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
native = pool.native

AUXILIARY = ("20200511", "20200514", "20200706", "20200719")
REFERENCE_DAY = pool.EARLY
SETS = ("aux_equal", "aux_stratified", "aux_all", "combined", "july_singleton", "aux_singleton_stratified")
INPUTS = {"phase": (1, 3), "reverse": (2, 3)}
LOCK = HERE / "compare_calibration.json"


def all_samples(banks):
    return tuple(np.concatenate(parts) for parts in zip(*banks.values()))


def balanced_days(banks, origin_counts):
    selected = {day: [] for day in banks}
    for value, target in ((True, origin_counts[0]), (False, origin_counts[1])):
        remaining = {day: deque(np.flatnonzero(tags == value))
                     for day, (_, tags) in banks.items()}
        while target and any(remaining.values()):
            for day, positions in remaining.items():
                if target and positions:
                    selected[day].append(positions.popleft())
                    target -= 1
    return {day: (obs[ix], tags[ix]) for day, (obs, tags) in banks.items()
            if (ix := np.sort(np.asarray(selected[day], dtype=int))).size}


def stratified_days(banks, metadata, july_tags, july_scores, july_nominal):
    _, candidates = all_samples(banks)
    scores, nominal = all_samples(metadata)
    selected = []
    audit = {}
    for value, label in ((True, "ship"), (False, "explicit_nonship")):
        targets = np.flatnonzero(july_tags == value)
        supply = np.flatnonzero(candidates == value)
        target_scores = july_scores[targets]
        observed_scores = scores[supply]
        bounds = np.quantile(target_scores, [1/3, 2/3])
        wanted_bins = np.searchsorted(bounds, target_scores, side="right")
        input_bins = np.searchsorted(bounds, observed_scores, side="right")
        diff_nominal = july_nominal[targets, None] != nominal[supply]
        mismatch = diff_nominal | (wanted_bins[:, None] != input_bins)
        distance = np.abs(target_scores[:, None] - observed_scores)
        width = len(targets) + 1
        paired, used = linear_sum_assignment(
            width ** 2 * mismatch + width * diff_nominal + distance / max(1., distance.max(initial=0.)))
        selected.extend(supply[used])
        audit[label] = dict(target=len(targets), selected=len(used), score_bin_bounds=bounds.tolist(),
            exact_score_bin_and_nominal=int((~mismatch[paired, used]).sum()),
            exact_nominal=int((~diff_nominal[paired, used]).sum()),
            target_cells=dict(sorted(Counter(f"{int(n)}/{b}" for n,b in zip(july_nominal[targets], wanted_bins)).items())),
            selected_cells=dict(sorted(Counter(f"{int(n)}/{b}" for n,b in zip(nominal[supply[used]], input_bins[used])).items())))
    results, cursor = {}, 0
    selected = np.sort(np.asarray(selected, dtype=int))
    for day, (obs, tags) in banks.items():
        limit = cursor + len(tags)
        indexes = selected[(cursor <= selected) & (selected < limit)] - cursor
        if len(indexes):
            results[day] = obs[indexes], tags[indexes]
        cursor = limit
    assert sum(len(v[1]) for v in results.values()) == len(selected)
    return results, audit


def label_count(tags):
    return dict(ship=int(tags.sum()), explicit_nonship=int((~tags).sum()))


def labels_by_date(banks):
    return {day: label_count(y) for day, (_, y) in banks.items()}


def july_bank(data, project, scorer, old, first):
    import torch
    torch.set_num_threads(6)
    source = native.july.bootstrap(project)
    models, device = native.july.weights(source, data)
    values = native.older_one(REFERENCE_DAY, data, source, models, device, old)
    entry = native.raw_entry(REFERENCE_DAY, values, first, True)
    rd, refs, _, aff, inv, obs, support, nominal, _, receipt = entry
    tags = np.asarray([role for _, role in scorer.mark(rd, refs, aff, inv)])
    admissible = support & np.isin(tags, native.phase.KNOWN)
    y = tags[admissible] == "tp"
    assert (len(rd), int(support.sum()), int(y.sum()), int((~y).sum())) == (131, 115, 48, 15)
    clean = np.zeros(len(y), dtype=bool)
    used = set()
    neighbours = pool.neighbours(rd[admissible], refs, aff, inv)
    for j, near in enumerate(neighbours):
        if len(near) == 1 and near[0] not in used:
            assert refs[near[0]][0] == ("ship" if y[j] else "nonship")
            clean[j] = True
            used.add(near[0])
    return obs[admissible], y, receipt, rd[admissible, 0], nominal[admissible], clean


def auxiliary_banks(data, cutoff):
    banks, diagnostics, metadata = {}, {}, {}
    for day in AUXILIARY:
        path = data / HERE.name / f"{day}_train.npz"
        with np.load(path, allow_pickle=False) as bank:
            calls, features, tags, nominal = (bank[k] for k in ("calls", "features", "is_ship", "nominal"))
        n = len(calls)
        assert calls.shape == (n, 3) and features.shape == (n, len(native.ARMS))
        assert tags.dtype == nominal.dtype == np.bool_
        assert tags.shape == nominal.shape == (n,)
        assert np.isfinite(calls).all() and np.isfinite(features).all()
        assert (calls[:, 0] >= cutoff).all() and (np.diff(calls[:, 0]) <= 0).all()
        assert len(np.unique(calls[:, 1:], axis=0)) == n
        banks[day] = features, tags
        metadata[day] = calls[:, 0], nominal
        diagnostics[day] = dict(label_count(tags), complete=n, also_nominal=int(nominal.sum()),
                                original_rd_score_range=[float(calls[-1, 0]), float(calls[0, 0])] if n else None)
    return banks, diagnostics, metadata


def physical_diagnostics(banks):
    return {day: dict(raw_phase_auc=native.phase.auc(y, x[:, 1]),
                      reverse_phase_auc=native.phase.auc(y, x[:, 2]),
                      incoherent_auc=native.phase.auc(y, x[:, 3]))
            for day, (x, y) in banks.items()}


def calibrate(data, project):
    scorer, old, first, _ = native.prepare(data, project)
    aux, aux_checks, aux_metadata = auxiliary_banks(data, first["wide"])
    observations, tags, july_checks, july_scores, july_nominal, clean = july_bank(data, project, scorer, old, first)
    single = {REFERENCE_DAY: (observations, tags)}
    sizes = (int(tags.sum()), int((~tags).sum()))
    strata, match_quality = stratified_days(aux, aux_metadata, tags, july_scores, july_nominal)
    clean_strata, clean_quality = stratified_days(
        aux, aux_metadata, tags[clean], july_scores[clean], july_nominal[clean])
    pools = {"july": single, "aux_equal": balanced_days(aux, sizes),
             "aux_stratified": strata, "aux_all": aux, "combined": {**aux, **single},
             "july_singleton": {REFERENCE_DAY: (observations[clean], tags[clean])},
             "aux_singleton_stratified": clean_strata}
    legacy = native.phase.lock_cut(observations[tags, 1])
    retained = int((observations[tags, 1] >= legacy).sum())
    assert retained == 46
    models = {}
    details = {}
    for group, samples in pools.items():
        x, y = all_samples(samples) if samples else (np.zeros((0, len(native.ARMS))), tags[:0])
        details[group] = dict(counts=label_count(y), by_day=labels_by_date(samples), arms={})
        if not y.any() or not (~y).any():
            details[group]["status"] = "cannot_fit_both_classes"
            continue
        for arm, cols in INPUTS.items():
            model = pool.train_gate(x[:, cols], y)
            july_scores = pool.predict(observations[:, cols], model)
            model["cutoff"] = float(np.sort(july_scores[tags])[-retained])
            passed = july_scores >= model["cutoff"]
            assert int((passed & tags).sum()) == retained
            models[f"{arm}_{group}"] = model
            details[group]["arms"][arm] = dict(iterations=model["iterations"],
                                               coefficient_direction=[int(np.sign(w)) for w in model["params"][1:]],
                                               july_reference_ship_kept=int((passed & tags).sum()),
                                               july_reference_explicit_nonship_kept=int((passed & ~tags).sum()))
    previous = native.get(PUBLIC / "west_early_coherent_pool" / "calibration.json")
    for arm in INPUTS:
        old_fit = previous["models"][f"{arm}_wide"]
        new_fit = details["july"]["arms"][arm]
        assert old_fit["common_wide_kept_ship"] == new_fit["july_reference_ship_kept"]
        assert old_fit["common_wide_kept_explicit_nonship"] == new_fit["july_reference_explicit_nonship_kept"]
    scratch = data / HERE.name
    native.save(scratch / "compare_private_fit.json", dict(route=first, legacy=legacy, models=models))
    report = dict(fit_dates=list(AUXILIARY) + [REFERENCE_DAY], fitted_two_features=True,
                  july_gate=dict(date=REFERENCE_DAY, known_ships=sizes[0], target_ship_retained=retained,
                                 known_explicit_nonships=sizes[1], raw_support=july_checks),
                  auxiliary_measurements=aux_checks, raw_physical_separation_by_day=physical_diagnostics({**aux, **single}),
                  strata_match=match_quality, singleton_admission_strata_match=clean_quality, pools=details,
                  late_dates_used_for_fit=False, formal_confirmation_scored=False)
    native.save(LOCK, report)
    print({group: v["counts"] for group, v in details.items()}, flush=True)


def acquire_pair(scorer, entry, route, state, auxiliary_group):
    old_arms = {"rd": "rd", "legacy": "legacy"}
    wide = {f"{arm}_wide": f"{arm}_july" for arm in INPUTS}
    extended = {f"{arm}_extended": f"{arm}_{auxiliary_group}" for arm in INPUTS}
    names = {**old_arms, **wide, **extended}
    weights = {k: state["models"][v] for k, v in {**wide, **extended}.items()}
    folds, diagnostics, known = pool.late_group(
        scorer, entry, route, {"models": weights, "legacy": state["legacy"]})
    for group, (n, a, rows, display) in folds.items():
        folds[group] = n, a, {names[k]: v for k, v in rows.items()}, display
        y, values = known[group]
        known[group] = y, {names[k]: v for k, v in values.items()}
        for key in ("all_at_fixed_lock", "diagnostics"):
            diagnostics[group][key] = {names[k]: v for k, v in diagnostics[group][key].items()}
    return folds, diagnostics, known


def compare_pools(scorer, entry, route, state, requested_groups=SETS):
    fitted = state["models"]
    groups = [s for s in requested_groups if all(f"{a}_{s}" in fitted for a in INPUTS)]
    first = groups[0] if groups else "july"
    rows, diagnostics, known = acquire_pair(scorer, entry, route, state, first)
    for study in groups[1:]:
        more_rows, more_diagnostics, more_known = acquire_pair(scorer, entry, route, state, study)
        for group in route:
            added = {f"{arm}_{study}" for arm in INPUTS}
            assert rows[group][:2] == more_rows[group][:2]
            before = rows[group][2]
            other = more_rows[group][2]
            for arm in other.keys() - added:
                assert before[arm] == other[arm]
            before.update({a: other[a] for a in added})
            np.testing.assert_array_equal(known[group][0], more_known[group][0])
            known[group][1].update({a: more_known[group][1][a] for a in added})
            for key in ("all_at_fixed_lock", "diagnostics"):
                diagnostics[group][key].update({a: more_diagnostics[group][key][a] for a in added})
    return rows, diagnostics, known


def pool_historical(scorer, histories, identities, reports):
    pooled = {}
    for scope, days in histories.items():
        extent, marks = native.aggregate_marks(days)
        pooled[scope] = {}
        for group, (n, area) in extent.items():
            laws = {}
            diagnostics = [day[scope][group] for day in reports.values()]
            known = identities[scope][group]
            y = np.concatenate([v for v, _ in known])
            for arm, assigned in marks[group].items():
                ranking = scorer.summaries(assigned, n, area, {})["ranking"]
                scores = np.concatenate([v[arm] for _, v in known])
                laws[arm] = dict(
                    fixed=pool.fixed_counts(assigned, n, area),
                    posthoc_same136=native.point(assigned, n, area, 136) if scope == "full" else None,
                    posthoc_first80=ranking["first_group_at_recall80"],
                    posthoc_max_tp_at_area_budget=ranking["max_tp_at_area_budget"],
                    known_auc=native.phase.auc(y, scores),
                    known_paired_wins=sum(v["diagnostics"][arm]["pair_wins"] for v in diagnostics),
                    known_paired_ties=sum(v["diagnostics"][arm]["pair_ties"] for v in diagnostics))
            pooled[scope][group] = dict(ref_ships=n, area_km2=area, budget=int(area//1000),
                candidates=sum(v["candidates"] for v in diagnostics),
                complete=sum(v["complete"] for v in diagnostics),
                known_roles=sum((v["known_roles"] for v in diagnostics), Counter()),
                matched_pairs=sum(v["pairs"] for v in diagnostics), arms=laws)
    return pooled


def evaluate(data, project):
    scorer, _, first, _ = native.prepare(data, project)
    fit = data / HERE.name / "compare_private_fit.json"
    hashes = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (LOCK, fit))
    state = native.get(fit)
    assert first == state["route"]
    previous = native.get(PUBLIC / "west_early_coherent_pool" / "results.json")
    histories = defaultdict(dict)
    identities = defaultdict(lambda: defaultdict(list))
    reports = {}
    for day in native.DAYS:
        reports[day] = {}
        for scope, values in native.mask_banks(day, data):
            entry = native.raw_entry(day, values, first, True)
            rows, checks, known = compare_pools(scorer, entry, first, state)
            for group, variants in checks.items():
                previous_group = previous["daily"][day][scope][group]
                for model in ("rd", "legacy", "phase_july", "reverse_july"):
                    prior_name = model.replace("_july", "_wide")
                    assert variants["all_at_fixed_lock"][model] == previous_group["all_at_fixed_lock"][prior_name]
                    assert variants["diagnostics"][model] == previous_group["diagnostics"][prior_name]
                identities[scope][group].append(known[group])
            histories[scope][day] = rows
            reports[day][scope] = checks
            print(day, scope, {n: (v["tp"], v["fp"]) for n,v in checks["compact"]["all_at_fixed_lock"].items()},
                  flush=True)
    pooled = pool_historical(scorer, histories, identities, reports)
    assert pooled["full"]["compact"]["candidates"] == 624
    assert set(reports) == set(native.DAYS)
    assert tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (LOCK, fit)) == hashes
    native.save(HERE / "compare_results.json", dict(calibration_sha256=hashes[0],
                pooled=pooled, daily=reports, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    (calibrate if args.stage == "calibrate" else evaluate)(args.data, args.project)

