"""Use July verified nonship neighborhoods to veto a fixed RD operating point."""
import argparse
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CONFIRM = PUBLIC / "west_rd_confirm_only_demote"
sys.path.insert(0, str(CONFIRM))

import confirm
from confirm import alignment
from prototypes import group_rows, prepare_training, read

METHODS = ("near_nonship", "ship_protected", "shuffled_protected")
WIDTHS = (0., .125, .25, .5, 1., 2.)


def distance_to_pair(query, prototypes):
    distances = cdist(query, prototypes, metric="sqeuclidean")
    closest = np.partition(distances, 1, axis=1)[:, :2]
    return closest.mean(axis=1) / query.shape[1]


def penalties(x, anchors, ship):
    near_bad = distance_to_pair(x, anchors[~ship])
    near_good = distance_to_pair(x, anchors[ship])
    negative = np.exp(-near_bad)
    protection = -np.expm1(-np.maximum(near_good - near_bad, 0.))
    return negative, negative * protection


def permute_roles(labels, days, rng):
    shuffled = labels.copy()
    for day in np.unique(days):
        keep = np.flatnonzero(days == day)
        shuffled[keep] = rng.permutation(labels[keep])
        assert shuffled[keep].sum() == labels[keep].sum()
    return shuffled


def fit(r, project, data):
    core, measurements, indices, labels, previous_dates = prepare_training(r, project, data)
    raw_train = np.vstack([values for _, values in measurements])
    days = np.concatenate([np.repeat(day, len(values)) for day, values in measurements])[indices]
    group_summary, base_iterations = core.finish(raw_train, indices, labels)
    previous = read(PUBLIC / "west_guard_monotone_prototypes/lock.json")["training"]
    if previous_dates != previous["fit_dates"] or group_summary != previous["groups"] or base_iterations != previous["linear_solver_steps"]:
        raise ValueError("Historical alignment fitting basis changed")
    known = raw_train[indices]
    strata = group_rows(known, core.threshold)
    z = (known - core.center) / core.spread
    prototypes = {}
    counts = {}
    seeds = tuple(np.random.default_rng(seed) for seed in alignment.SEEDS)
    for group in core.suppliers:
        keep = strata == group
        y = labels[keep]
        if min(int(y.sum()), int((~y).sum())) < 2:
            continue
        mask = np.isfinite(z[keep]).all(axis=0)
        x = z[keep][:, mask]
        alternatives = tuple(permute_roles(y, days[keep], rng) for rng in seeds)
        prototypes[group] = mask, x, y, alternatives
        counts[str(group)] = dict(
            ships=int(y.sum()), explicit_nonships=int((~y).sum()), measured_inputs=int(mask.sum()),
            shuffled_changed_labels=[int(np.count_nonzero(variant != y)) for variant in alternatives],
        )
    return (core, prototypes), dict(groups=counts, previous_fit_reproduced=True,
                                    no_late_identities_read=True)


def build(r, cfar, local, project, data, day, learned, local_models, local_width, first_width, receipts):
    core, prototypes = learned
    matrix = core.condition["load_matrix"](r.engine, data, project, day, "full")
    raw = core.measurements(r, project, data, day, matrix)
    z = (raw - core.center) / core.spread
    groups = group_rows(raw, core.threshold)
    calls, support, design = local.signals(data, project, day, ("full",))["full"]
    np.testing.assert_array_equal(calls, matrix.calls)
    local_output = local.correction(calls, support["all"], design["local"], local_models["local"], local_width)
    old_linear = core.predict(raw)[:, 0]
    base = confirm.demote(local_output, confirm.veto(old_linear, calls[:, 0], r.CUT, False), first_width)
    guard = {name: np.zeros(len(raw)) for name in METHODS}
    measured = np.zeros(len(raw), dtype=bool)
    for group, (mask, x, y, alternatives) in prototypes.items():
        ready = groups == group
        if not ready.any():
            continue
        query = z[ready][:, mask]
        guard["near_nonship"][ready], guard["ship_protected"][ready] = penalties(query, x, y)
        guard["shuffled_protected"][ready] = np.mean([penalties(query, x, variant)[1] for variant in alternatives], axis=0)
        measured |= ready
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in local.EARLY)
    receipts[day] = dict(candidates=len(calls), template_support=int(measured.sum()))
    print(day, len(calls), int(measured.sum()), flush=True)
    return graph, {"stacked": base}, guard


def run(project, data, output, *, calibrate_followup=None):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    model, fit_report = fit(r, project, data)
    import study_local as local

    local_models, local_fit = local.train(data, project)
    prior_local = read(confirm.LOCAL / "lock.json")
    if local_fit != prior_local["fit"]:
        raise ValueError("The inherited local detector did not reproduce its fit")
    local_width = prior_local["selected"]["all_local"]["cal_recall80"]["strength"]
    prior = read(CONFIRM / "lock.json")["bases"]["local"]
    first = prior["methods"]["aligned_global"]["chosen"]
    cut = prior["frozen_threshold"]
    scope = {}

    def frame(day):
        return build(r, cfar, local, project, data, day, model, local_models, local_width, first["width"], scope)

    api = r.engine.earlier_score
    early = {day: frame(day) for day in local.EARLY}
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    baseline = api.snapshot(confirm.ranked(r, early, "stacked", "baseline", 0., cut)[0], cut, n, area)
    alignment.baseline_difference(first["point"], baseline)
    if calibrate_followup is not None:
        def late_frames():
            return {day: frame(day) for day in local.LATE}

        return calibrate_followup(r, cfar, early, late_frames, cut, scope, fit_report, output)
    locked = {}
    for method in METHODS:
        rows = []
        for width in WIDTHS:
            ranking, attempts = confirm.ranked(r, early, "stacked", method, width, cut)
            point = api.snapshot(ranking, cut, n, area)
            rows.append(dict(width=width, point=point, emitted=attempts, preserves_daily_hits=confirm.preserves_daily_hits(point, baseline)))
        def order(row):
            point = row["point"]
            return point["breakdown"].get("explicit_nonship", 0), point["fp"], row["width"]
        choice = min((row for row in rows if row["preserves_daily_hits"]), key=order)
        locked[method] = dict(selected=choice, trials=rows)
    lock = output / "lock.json"
    r.engine.save(lock, dict(
        baseline=baseline, prototype_fit=fit_report, early_support=scope.copy(), fixed_workpoint=cut,
        methods=locked, protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        late_identities_used_for_lock=False, formal_confirmation_scored=False,
    ))
    print("Verified-nonship guard frozen with both July areas preserved.", flush=True)

    late = {day: frame(day) for day in local.LATE}
    area, n = r.engine.SCOPES["full"]

    def summarize(name, width):
        ranking, counts = confirm.ranked(r, late, "stacked", name, width, cut)
        _, same = cfar.prefix_metrics(ranking, ceil(.8 * n))
        bounds = api.summarize(ranking, n, area)
        return dict(width=width, frozen=api.snapshot(ranking, cut, n, area), emitted=counts,
                    same132=api.snapshot(ranking, same, n, area),
                    area_budget=api.snapshot(ranking, bounds["area"], n, area),
                    area_budget_precision90=api.snapshot(ranking, bounds["area_precision90"], n, area))

    base = summarize("baseline", 0.)
    expected = read(CONFIRM / "results.json")["arms"]["local"]["aligned_global"]["locked"]["frozen"]
    alignment.baseline_difference(expected, base["frozen"])
    report = {name: dict(frozen=summarize(name, value["selected"]["width"]), common_half=summarize(name, .5))
              for name, value in locked.items()}
    r.engine.save(output / "results.json", dict(
        baseline=base, arms=report, template_support=scope, historical_workpoint_reproduced=True,
        area_km2=area, reference_ships=n, lock_sha256=sha256(lock.read_bytes()).hexdigest(),
        formal_confirmation_scored=False,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in names):
        raise FileExistsError("Existing nonship-neighborhood receipt")
    with TemporaryDirectory(prefix="west_verified_nonship_", dir=args.data) as scratch:
        work = Path(scratch)
        run(args.project, args.data, work)
        if args.verify:
            result = {}
            for name in names:
                data = (work / name).read_bytes()
                if data != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
                result[name] = sha256(data).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(dict(byte_exact=result, formal_confirmation_scored=False),
                                                               indent=2) + "\n", encoding="utf8")
        else:
            for name in names:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
