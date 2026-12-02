"""Test additional July reference identities at fixed raw support and candidate route."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in ("echo_native_confirmation", "echo_spatial_shape")]
import confirm_native as native
from shape_stage import train_gate, predict

EARLY = "20200724"
COLUMNS = {"phase_wide": (1, 3), "phase_extended": (1, 3),
           "reverse_wide": (2, 3), "reverse_extended": (2, 3)}
NAME = HERE.name


def neighbours(calls, refs, aff, inverse):
    col, row = calls[:, [2, 1]].T
    lon, lat = np.deg2rad(inverse.transform(*(aff * (col + .5, row + .5))))
    points = 6371008.8 * np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    return cKDTree(np.stack([point for _, point in refs])).query_ball_point(points, 200.)


def new_candidates(nearby, role, wide_n, seen_rows):
    seen = {k for i in seen_rows for k in nearby[i]}
    options = defaultdict(list)
    for i, ids in enumerate(nearby[wide_n:], start=wide_n):
        if len(ids) != 1:
            continue
        ref = ids[0]
        if ref not in seen and role[ref] in {"ship", "nonship"} and len(options[ref]) < 3:
            options[ref].append(i)
    return options, seen


def output_name(kind, study):
    return f"{kind}.json" if study == "strict" else f"{kind}_support_recovery.json"


def fixed_counts(marks, n, area):
    from score_ground import metrics
    result = metrics(Counter(k for _, k in marks), n, area, None)
    result.pop("threshold")
    return result


def calibrate(data, project, study):
    import torch
    scorer, old, first, _ = native.prepare(data, project)
    torch.set_num_threads(6)
    source = native.july.bootstrap(project)
    nets, device = native.july.weights(source, data)
    rd, refs, area, aff, inv = native.older_one(EARLY, data, source, nets, device, old)
    assert (np.diff(rd[:, 0]) <= 0).all()
    wide_n = int((rd[:, 0] >= first["wide"]).sum())
    assert wide_n == 131
    roles = np.asarray([r for r, _ in refs])
    near = neighbours(rd, refs, aff, inv)
    old_tags = np.asarray([k for _, k in scorer.mark(rd[:wide_n], refs, aff, inv)])
    if study == "supported":
        _, measured_wide, _, _, _ = native.measurements(EARLY, rd[:wide_n], True)
        seen_rows = np.flatnonzero(measured_wide & np.isin(old_tags, native.phase.KNOWN))
    else:
        seen_rows = range(wide_n)
    options, seen = new_candidates(near, roles, wide_n, seen_rows)
    examine = np.r_[np.arange(wide_n), np.sort(np.concatenate(list(options.values())))].astype(int) if options else np.arange(wide_n)
    rated = rd[examine]
    x, complete, nominal, _, info = native.measurements(EARLY, rated, True)
    supported = set(examine[complete])
    new = {ref: next((i for i in ix if i in supported), None) for ref, ix in options.items()}
    new = {ref: i for ref, i in new.items() if i is not None}
    assert all(i >= wide_n and len(near[i]) == 1 and near[i][0] == ref for ref, i in new.items())
    assert set(new).isdisjoint(seen)
    broad_index = np.searchsorted(examine, list(new.values()))
    broad_tags = np.asarray([roles[ref] == "ship" for ref in new], dtype=bool)
    if study == "supported":
        np.testing.assert_array_equal(complete[:wide_n], measured_wide)
    old_keep = complete[:wide_n] & np.isin(old_tags, native.phase.KNOWN)
    old_index = np.flatnonzero(old_keep)
    y = old_tags[old_index] == "tp"
    assert (int(y.sum()), int((~y).sum())) == (48, 15)
    legacy = native.phase.lock_cut(x[old_index[y], 1])
    target = int((x[old_index[y], 1] >= legacy).sum())
    assert target == 46
    model_info = {}
    models = {}
    for name, cols in COLUMNS.items():
        if name.endswith("extended"):
            ix, labels = np.r_[old_index, broad_index], np.r_[y, broad_tags]
        else:
            ix, labels = old_index, y
        model = train_gate(x[ix][:, cols], labels)
        values = predict(x[old_index][:, cols], model)
        model["cutoff"] = float(np.sort(values[y])[-target])
        passed = values >= model["cutoff"]
        assert int((passed & y).sum()) == target
        models[name] = model
        model_info[name] = dict(train_ship=int(labels.sum()), train_explicit_nonship=int((~labels).sum()),
                                common_wide_kept_ship=int((passed & y).sum()),
                                common_wide_kept_explicit_nonship=int((passed & ~y).sum()),
                                fit_iterations=model["iterations"])
    checks = dict(date=EARLY, study=study, exclusion_wide_candidate_count=len(seen_rows), candidate_count=len(rd), old_wide=wide_n, routed_wide_complete=int(complete[:wide_n].sum()),
                  wide_known=Counter(old_tags[old_index]), area_km2=area, reference_roles=Counter(roles),
                  wide_covered_reference_roles=Counter(roles[list(seen)]),
                  candidate_supported_low_band=Counter(roles[list(new)]),
                  low_band_references_with_unique_eligible_call=Counter(roles[list(options)]),
                  low_band_candidates_measured=len(examine)-wide_n, admitted_nominal_low_band=int(nominal[broad_index].sum()),
                  measurement=info, observed_score_bounds=(float(rd[-1,0]), float(rd[wide_n-1,0])),
                  models=model_info, replay_used_to_train=False)
    state = data / NAME
    state.mkdir(exist_ok=True)
    native.save(state / f"local_fit_{study}.json", dict(route=first, models=models, legacy=legacy))
    native.save(HERE / output_name("calibration", study), checks)
    print("calibration", checks, flush=True)


def late_group(scorer, entry, first, state):
    rd, refs, area, aff, inv, x, complete, nominal, beams, _ = entry
    results = {}
    diagnostics = {}
    records = {}
    n = sum(k == "ship" for k, _ in refs)
    for group, cut in first.items():
        eligible = rd[:, 0] >= cut
        calls, features = rd[eligible], x[eligible]
        has = complete[eligible]
        initial = scorer.mark(calls, refs, aff, inv)
        labels = np.asarray([k for _, k in initial])
        known = has & np.isin(labels, native.phase.KNOWN)
        pairs = native.phase.pairs(labels, known, beams[eligible], calls[:, 0])
        outcomes = {"rd": initial}
        score = {"rd": calls[:, 0], "legacy": features[:, 1]}
        fallback = (~has) | (features[:, 1] >= state["legacy"])
        outcomes["legacy"] = scorer.mark(calls[fallback], refs, aff, inv)
        for name, cols in COLUMNS.items():
            values = np.full(len(calls), np.nan)
            model = state["models"][name]
            values[has] = predict(features[has][:, cols], model)
            passed = fallback.copy()
            passed[has] = values[has] >= model["cutoff"]
            assert np.array_equal(passed[~has], fallback[~has])
            score[name] = values
            outcomes[name] = scorer.mark(calls[passed], refs, aff, inv)
        results[group] = (n, area, outcomes, {})
        y = labels[known] == "tp"
        rec = {}
        for name, vals in score.items():
            delta = vals[pairs[:, 0]] - vals[pairs[:, 1]]
            rec[name] = dict(auc_known=native.phase.auc(y, vals[known]), pair_wins=int((delta > 0).sum()),
                             pair_ties=int((delta == 0).sum()))
        diagnostics[group] = dict(candidates=len(calls), complete=int(has.sum()),
                                  nominal=int(nominal[eligible].sum()), known_roles=Counter(labels[known]),
                                  pairs=len(pairs), diagnostics=rec,
                                  all_at_fixed_lock={k: fixed_counts(v, n, area) for k,v in outcomes.items()})
        records[group] = (y, {name: vals[known] for name, vals in score.items()})
    return results, diagnostics, records


def evaluate(data, project, study):
    scorer, _, first, _ = native.prepare(data, project)
    lock = HERE / output_name("calibration", study)
    fit_path = data / NAME / f"local_fit_{study}.json"
    hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in (lock, fit_path))
    state = native.get(fit_path)
    assert state["route"] == first
    archive = native.get(PUBLIC / "echo_native_confirmation" / "results.json")
    scopes = defaultdict(dict)
    diagnostics = {}
    combinations = defaultdict(lambda: defaultdict(list))
    for day in native.DAYS:
        diagnostics[day] = {}
        for scope, values in native.mask_banks(day, data):
            entry = native.raw_entry(day, values, first, True)
            by_group, checks, records = late_group(scorer, entry, first, state)
            scopes[scope][day] = by_group
            diagnostics[day][scope] = checks
            prior = archive["daily"][day][scope]
            for group in first:
                fixed = checks[group]["all_at_fixed_lock"]
                assert fixed["rd"]["breakdown"] == prior[group]["fixed_old_first_stage"]["base"]
                assert fixed["legacy"]["breakdown"] == prior[group]["fixed_old_first_stage"]["gate_phase256"]
                combinations[scope][group].append(records[group])
            print(day, scope, {k:(v["tp"], v["fp"]) for k,v in checks["compact"]["all_at_fixed_lock"].items()}, flush=True)
    pooled = {}
    for scope, day_sets in scopes.items():
        extent, marks = native.aggregate_marks(day_sets)
        pooled[scope] = {}
        for group, (n, area) in extent.items():
            reports = {}
            labels = np.concatenate([y for y, _ in combinations[scope][group]])
            for arm, rows in marks[group].items():
                record = fixed_counts(rows, n, area)
                ranked = scorer.summaries(rows, n, area, {})["ranking"]
                vals = np.concatenate([v[arm] for _, v in combinations[scope][group]])
                children = [day[scope][group] for day in diagnostics.values()]
                reports[arm] = dict(fixed=record, posthoc_same136=native.point(rows,n,area,136) if scope=="full" else None,
                                    posthoc_first80=ranked["first_group_at_recall80"],
                                    posthoc_max_tp_at_area_budget=ranked["max_tp_at_area_budget"],
                                    known_auc=native.phase.auc(labels, vals),
                                    known_paired_wins=sum(v["diagnostics"][arm]["pair_wins"] for v in children),
                                    known_paired_ties=sum(v["diagnostics"][arm]["pair_ties"] for v in children))
            checks = [day[scope][group] for day in diagnostics.values()]
            pooled[scope][group] = dict(ref_ships=n, area_km2=area, budget=int(area//1000),
                                       candidates=sum(v["candidates"] for v in checks),
                                       complete=sum(v["complete"] for v in checks),
                                       known_roles=sum((v["known_roles"] for v in checks), Counter()),
                                       known_pairs=sum(v["pairs"] for v in checks), arms=reports)
    assert pooled["full"]["compact"]["candidates"] == 624
    assert tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in (lock, fit_path)) == hashes
    native.save(HERE / output_name("results", study), dict(calibration_sha256=hashes[0], pooled=pooled, daily=diagnostics,
                 study=study, direct_phase_256_observations=True, confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate","evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--study", choices=("strict", "supported"), default="strict")
    args = parser.parse_args()
    (calibrate if args.stage == "calibrate" else evaluate)(args.data, args.project, args.study)
