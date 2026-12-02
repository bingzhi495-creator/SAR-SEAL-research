"""Train a bounded correction and lock it without losing original July identities."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from bank import HERE, PUBLIC, INCOHERENT, PHASE, admitted, coordinates, dump, native

sys.path.insert(0, str(PUBLIC / "echo_spatial_shape"))
from shape_stage import predict, train_gate

ARMS = ("rd_trim", "native_only", "focus_only", "joined", "shuffled_focus")
GAINS = (.25, .5, 1., 2.)
JULY = ("20200719", "20200724")
BASE = PUBLIC / "echo_native_confirmation"


def frozen_neighbours(calls, refs, aff, inv):
    arr = np.asarray([p for _, p in refs])
    points = coordinates(calls, aff, inv)
    candidates = cKDTree(arr).query_ball_point(points, 200.)
    return [sorted(ids, key=lambda i: np.linalg.norm(point - arr[i]))
            for ids, point in zip(candidates, points, strict=True)]


def match(order, adjacent, labels):
    used = set()
    counts = Counter()
    for row in order:
        indices = adjacent[row]
        ship = next((k for k in indices if labels[k] == "ship" and k not in used), None)
        if ship is not None:
            used.add(ship)
            counts["tp"] += 1
        else:
            near = {labels[k] for k in indices}
            if "ship" in near:
                counts["duplicate"] += 1
            elif "uncertain" in near:
                counts["ignored"] += 1
            else:
                counts["explicit_nonship" if "nonship" in near else "unmatched"] += 1
    return used, counts


def extra(c):
    return c["explicit_nonship"] + c["unmatched"] + c["duplicate"]


def features(rec, dates, shuffle):
    ok = rec["fit_avail"]
    phase = rec["x"][ok][:, [PHASE, INCOHERENT]]
    focus = rec["matched_features"][ok].copy()
    focus[:, 0] *= -1 / 200.
    if shuffle:
        rng = np.random.default_rng([1219, int(dates)])
        rank = np.argsort(rec["calls"][ok, 0], kind="stable")
        for group in np.array_split(rank, 4):
            focus[group] = focus[rng.permutation(group)]
    return phase, focus


def design(rec, arm, date):
    first, second = features(rec, date, arm == "shuffled_focus")
    if arm == "native_only":
        second = np.zeros_like(second)
    if arm == "focus_only":
        first = np.zeros_like(first)
    return np.column_stack((first, second))


def fusion(rec, arm, date, model, gain):
    score = rec["calls"][:, 0].copy()
    ok = rec["fit_avail"]
    if model is not None and ok.any():
        score[ok] += gain * np.clip(predict(design(rec, arm, date), model), -1., 1.)
    np.testing.assert_array_equal(score[~ok], rec["calls"][~ok, 0])
    return score


def route_mask(rec, scope):
    return rec["tight"] if scope == "compact" else np.ones(len(rec["calls"]), dtype=bool)


def eligible_order(score, route, common, cutoff):
    r = np.flatnonzero(route & (~common | (score >= cutoff)))
    return r[np.argsort(-score[r], kind="stable")]


def choose(arm, model, rows, scope, score_builder=fusion):
    baseline = {}
    for date, (rec, neighbours, labels) in rows.items():
        where = route_mask(rec, scope)
        order = eligible_order(rec["calls"][:, 0], where, rec["fit_avail"], -np.inf)
        baseline[date] = match(order, neighbours, labels)
    choices = []
    for gain in (GAINS if model is not None else (0.,)):
        scores = {date: score_builder(rec, arm, date, model, gain) for date, (rec, _, _) in rows.items()}
        common_scores = [scores[date][route_mask(rec, scope) & rec["fit_avail"]]
                         for date, (rec, _, _) in rows.items()]
        values = np.unique(np.concatenate(common_scores))
        cuts = np.r_[values, np.nextafter(values[-1], np.inf)] if len(values) else np.array([0.])
        for cut in cuts:
            reports = {}
            for date, (rec, adjacent, labels) in rows.items():
                order = eligible_order(scores[date], route_mask(rec, scope), rec["fit_avail"], cut)
                ids, result = match(order, adjacent, labels)
                if not baseline[date][0] <= ids:
                    break
                reports[date] = dict(counts=dict(result), extra=extra(result))
            if len(reports) == len(rows):
                choices.append((sum(z["extra"] for z in reports.values()), gain, -float(cut), reports))
    if not choices:
        return dict(feasible=False), baseline
    _, gain, minus_cut, selected = min(choices, key=lambda z:z[:3])
    return dict(feasible=True, gain=gain, cutoff=-minus_cut, dates=selected), baseline


def calibrate(data, project, *, directory=HERE, build=admitted, arms=ARMS,
              design_builder=design, score_builder=fusion, extra_receipt=None):
    import torch

    torch.set_num_threads(6)
    scorer, old, route, _ = native.prepare(data, project)
    source = native.july.bootstrap(project)
    nets, device = native.july.weights(source, data)
    prepared = {day: native.raw_entry(day, native.older_one(day, data, source, nets, device, old),
                                      route, day == JULY[1]) for day in JULY}
    old_fit, info = native.fit_early(prepared[JULY[1]], scorer)
    assert info["known_roles"] == {"tp":48, "explicit_nonship":15}
    phase_cut = old_fit["phase256"]["gate"]
    rows = {}
    early_roles = None
    for day, entry in prepared.items():
        rec = build(entry, day, "cal", data, route, phase_cut)
        _, refs, area, aff, inv, *_ = entry
        calls = rec["calls"]
        roles = np.asarray([role for _, role in scorer.mark(calls, refs, aff, inv)])
        if day == JULY[1]:
            early_roles = roles
        near = frozen_neighbours(calls, refs, aff, inv)
        labels = [role for role, _ in refs]
        _, original = match(np.arange(len(calls)), near, labels)
        assert original == Counter(roles)
        rows[day] = rec, near, labels
    seed = rows[JULY[1]][0]
    known = np.isin(early_roles, native.phase.KNOWN)[seed["fit_avail"]]
    truth = (early_roles[seed["fit_avail"]][known] == "tp")
    assert truth.any() and not truth.all()
    fitted = {arm: (None if arm=="rd_trim" else train_gate(design_builder(seed, arm, JULY[1])[known], truth))
              for arm in arms}
    locks = {}
    baseline_calibration = {}
    for scope in route:
        locks[scope] = {}
        for arm in arms:
            locks[scope][arm], original = choose(arm, fitted[arm], rows, scope, score_builder)
            baseline_calibration[scope] = {
                day: dict(reference_ships=rows[day][2].count("ship"), hits=len(ids), extra=extra(counts),
                          candidates=int(route_mask(rows[day][0],scope).sum()),
                          common_support=int((route_mask(rows[day][0],scope) & rows[day][0]["fit_avail"]).sum()))
                for day,(ids, counts) in original.items()}
    assert sum(row["reference_ships"] for row in baseline_calibration["compact"].values())==88
    path = data / directory.name
    path.mkdir(exist_ok=True)
    dump(path / "private_calibration.json", dict(models=fitted, locks=locks))
    receipt = {} if extra_receipt is None else extra_receipt(rows)
    dump(directory / "calibration.json", dict(fit_day=JULY[1], lock_days=JULY,
            fit_counts=dict(ship=int(truth.sum()), explicit_nonship=int((~truth).sum())),
            baseline_calibration=baseline_calibration, locks=locks, cutoff_preserves_baseline_ship_identities=True,
            formal_confirmation_scored=False, **receipt))
    print("Original counts",baseline_calibration,flush=True)
    print("Locked arms", {s: {a:x.get("gain") for a,x in ls.items()} for s,ls in locks.items()},flush=True)


def evaluate(data, project, *, directory=HERE, score_builder=fusion):
    scorer, _, route, _ = native.prepare(data, project)
    from score_ground import metrics

    scratch = data / directory.name
    private = native.get(scratch / "private_calibration.json")
    public = (directory / "calibration.json").read_bytes()
    assert private["locks"] == native.get(directory / "calibration.json")["locks"]
    previous = native.get(BASE / "results.json")
    by_day = {}
    totals = defaultdict(lambda: defaultdict(list))
    raw_order = defaultdict(lambda: defaultdict(list))
    ship_count = area_total = 0
    for day in native.DAYS:
        _, (_, refs, area, aff, inv) = next(native.mask_banks(day,data))
        ship_count += sum(role == "ship" for role,_ in refs)
        area_total += area
        with np.load(scratch / f"{day}_rows.npz", allow_pickle=False) as saved:
            rec = {k:saved[k] for k in saved.files}
        calls = rec["calls"]
        by_day[day] = {}
        for scope in route:
            where = route_mask(rec, scope)
            old = scorer.mark(calls[where], refs, aff, inv)
            counts = Counter(role for _,role in old)
            baseline = previous["daily"][day]["full"][scope]["fixed_old_first_stage"]["gate_phase256"]
            assert counts == baseline
            by_day[day][scope] = dict(legacy=dict(counts))
            totals[scope]["legacy"].extend(old)
            raw_order[scope]["legacy"].extend(old)
            for arm, spec in private["locks"][scope].items():
                if not spec["feasible"]:
                    continue
                score = score_builder(rec,arm,day,private["models"][arm],spec["gain"])
                revised = calls.copy()
                revised[:,0] = score
                order = eligible_order(score,where,rec["fit_avail"],spec["cutoff"])
                all_ranked = eligible_order(score,where,rec["fit_avail"],-np.inf)
                fallback = where & ~rec["fit_avail"]
                assert set(np.flatnonzero(fallback)) <= set(order)
                observed = scorer.mark(revised[order],refs,aff,inv)
                totals[scope][arm].extend(observed)
                raw_order[scope][arm].extend(scorer.mark(revised[all_ranked],refs,aff,inv))
                by_day[day][scope][arm] = dict(Counter(role for _,role in observed))
        print(day, {k:(v.get("tp",0), extra(Counter(v))) for k,v in by_day[day]["compact"].items()},flush=True)
    assert ship_count==169
    report={}
    for scope, forks in totals.items():
        report[scope]={}
        for arm, marks in forks.items():
            fixed = metrics(Counter(r for _,r in marks),ship_count,area_total,None)
            all_scores = sorted(raw_order[scope][arm], key=lambda m:-m[0])
            post = scorer.summaries(all_scores,ship_count,area_total,{})["ranking"]
            report[scope][arm] = dict(fixed=fixed, retrospective_same136=native.point(all_scores,ship_count,area_total,136),
                                     retrospective_max_at_area_budget=post["max_tp_at_area_budget"])
    assert public == (directory / "calibration.json").read_bytes()
    dump(directory / "results.json", dict(days=by_day,pooled=report,area_km2=area_total,reference_ships=ship_count,
            frozen_calibration_sha256=hashlib.sha256(public).hexdigest(),
            retrospective_uses_all_original_phase_accepted_rows=True,
            fixed_fallbacks_kept=True,formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate","evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args=parser.parse_args()
    (calibrate if args.stage=="calibrate" else evaluate)(args.data,args.project)
