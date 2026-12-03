"""Compare conditional measurement nuisances using ordinary West RD power features."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WIDTHS = (0., .25, .5, 1.)
BRANCHES = ("original", "support_only", "known_only", "pooled_nuisance", "two_nuisance",
            "random_two_nuisance", "shifted", "trimmed_controls")
SEED = 48593
EXTRA_ROLES = ("explicit_nonship", "unmatched", "duplicate")
MINIMUM_MATCHED = 20


@dataclass
class Bank:
    calls: np.ndarray
    axes: np.ndarray
    support: np.ndarray
    valid: np.ndarray


def read_bank(api, data, day, scope):
    path = api.audit.ordinary(data / "rd_local_scale_rank" / f"{day}_features.npz")
    with np.load(path, allow_pickle=False) as bank:
        calls = bank[f"{scope}_calls"]
        raw = bank[f"{scope}_features"]
        valid = bank[f"{scope}_valid"]
    vh, vv = raw[:, 3], raw[:, 5]
    inner = .5 * (vh + vv)
    outer = .5 * (raw[:, 7] + raw[:, 9])
    return Bank(calls, np.column_stack((inner, inner - outer, vh - vv)), raw[:, :2], valid)


def standardizer(samples):
    q1, mid, q3 = np.quantile(samples, [.25, .5, .75], axis=0)
    return mid, np.maximum(q3 - q1, .10)


def transformed(samples, scale):
    return np.clip((samples - scale[0]) / scale[1], -6., 6.)


def density(x):
    center = x.mean(axis=0)
    evidence = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    covariance = .5 * evidence + .5 * np.diag(np.maximum(np.diag(evidence), .15))
    return center, np.linalg.inv(covariance), float(np.linalg.slogdet(covariance)[1])


def distance(x, model):
    residual = x - model[0]
    return np.einsum("ij,jk,ik->i", residual, model[1], residual)


def log_density(x, model):
    degrees = 5.
    return -.5 * model[2] - .5 * (degrees + x.shape[1]) * np.log1p(distance(x, model) / degrees)


def log_nuisance(x, models):
    terms = [log_density(x, model) for model in models]
    return terms[0] if len(terms) == 1 else np.logaddexp(*terms) - np.log(2.)


def fit_models(x, y, controls, seed):
    ship, nonship = x[y == 2], x[y == 1]
    joint = np.vstack((nonship, controls))
    shuffled = np.random.default_rng(seed).permutation(joint)
    order = np.argsort(distance(controls, density(controls)), kind="stable")
    trimmed = controls[order[: int(np.ceil(.90 * len(controls)))]]
    return density(ship), {
        "known_only": (density(nonship),),
        "pooled_nuisance": (density(joint),),
        "two_nuisance": (density(nonship), density(controls)),
        "random_two_nuisance": (density(shuffled[:len(nonship)]), density(shuffled[len(nonship):])),
        "trimmed_controls": (density(nonship), density(trimmed)),
    }


def source_points(project, day):
    from early_reference import SCENE_FILES, ordinary, read, xyz

    product = read(project / SCENE_FILES[day])["product"]
    with ordinary(project / "engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig", newline="") as stream:
        points = {(float(row["detect_lon"]), float(row["detect_lat"])) for row in csv.DictReader(stream)
                  if row["SLC_product_identifier"] == product}
    return xyz(*np.array(sorted(points)).T)


def training_frame(api, data, project, day):
    bank = read_bank(api, data, day, "train")
    calibration = read_bank(api, data, day, "full")
    if set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, calibration.calls[:, 1:])):
        raise ValueError("Fitting and July calibration centers overlap")
    idx, roles, _ = api.labelled(data, project, day, bank.calls)
    labels = np.zeros(len(bank.calls), dtype=np.int8)
    labels[idx] = roles

    _, grid = api.references(project, data, day)
    xyz = api.sphere(bank.calls, grid)
    distances = cKDTree(source_points(project, day)).query(xyz)[0]
    blocks = bank.calls[:, 1:].astype(int) // 512
    anchor_blocks = {tuple(k) for k in blocks[labels > 0]}
    detached = np.array([tuple(k) not in anchor_blocks for k in blocks])
    near_lock = bank.calls[:, 0] >= api.RD_CUT - .5
    known = bank.valid & near_lock & (labels > 0)
    pool = bank.valid & near_lock & (distances > 600.) & detached & (labels == 0)

    # Each control is itself a peak of the same fixed original proposer.
    bins = np.floor(bank.calls[:, 0] / .5).astype(int)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(day)]))
    selected = []
    paired = np.zeros(len(bank.calls), dtype=bool)
    for k in sorted(set(bins[known])):
        available = np.flatnonzero(pool & (bins == k))
        if not len(available):
            continue
        here = known & (bins == k)
        selected.extend(rng.choice(available, min(len(available), int(here.sum())), replace=False))
        paired |= here
    chosen = np.asarray(selected, dtype=int)
    if not len(chosen) or not np.any(paired):
        raise ValueError("Detached controls and known peak score strata have no overlap")
    return (bank.axes[paired], labels[paired], bank.axes[chosen], bank.support[paired],
            dict(ships=int(np.sum(labels[paired] == 2)), explicit_nonships=int(np.sum(labels[paired] == 1)),
                 selected_measurement_controls=len(chosen), detached_eligible=len(np.flatnonzero(pool)),
                 known_rows_dropped_without_shared_score_layer=int((known & ~paired).sum()),
                 selected_controls_in_known_anchor_blocks=int((~detached[chosen]).sum()),
                 selected_controls_near_catalogue_items=int((distances[chosen] <= 600.).sum()),
                 support=np.quantile(bank.support[chosen], [.10, .5, .90], axis=0).tolist()))


def train(api, data, project):
    packs = {day: training_frame(api, data, project, day) for day in api.EARLY}
    axes, labels, controls, support = [np.concatenate(v) for v in zip(*(p[:4] for p in packs.values()))]
    if min(int((labels == 2).sum()), int((labels == 1).sum()), len(controls)) < MINIMUM_MATCHED:
        raise ValueError(f"Fewer than {MINIMUM_MATCHED} known ships/nonships or detached control peaks")
    scale = standardizer(axes)
    model = fit_models(transformed(axes, scale), labels, transformed(controls, scale), SEED)
    support_scale = standardizer(support)
    z = transformed(support, support_scale)
    support_model = density(z[labels == 2]), density(z[labels == 1])
    return scale, model, support_scale, support_model, {day: p[-1] for day, p in packs.items()}


def swap_axes(bank, day):
    axes = bank.axes.copy()
    groups = np.column_stack((np.floor(bank.calls[:, 0] / .5), np.floor(bank.support.mean(1) / .1))).astype(int)
    moved = np.zeros(len(groups), dtype=bool)
    rng = np.random.default_rng(np.random.SeedSequence([SEED + 1, int(day)]))
    for group in np.unique(groups[bank.valid], axis=0):
        ids = np.flatnonzero(bank.valid & (groups == group).all(1))
        ids = rng.permutation(ids)
        shift = max(1, len(ids) // 2)
        donors = np.roll(ids, shift)
        dist = np.linalg.norm(bank.calls[ids, 1:] - bank.calls[donors, 1:], axis=1) * 20.
        actual = dist >= 600.
        axes[ids[actual]] = bank.axes[donors[actual]]
        moved[ids[actual]] = True
    return axes, moved


def unscaled(bank, day, fit):
    scale, (ship, alternatives), support_scale, (ship_support, other_support), _ = fit
    real = transformed(bank.axes, scale)
    alternate, moved = swap_axes(bank, day)
    wrong = transformed(alternate, scale)
    support = transformed(bank.support, support_scale)
    values = {name: log_density(real, ship) - log_nuisance(real, nuisance)
              for name, nuisance in alternatives.items()}
    values["shifted"] = log_density(wrong, ship) - log_nuisance(wrong, alternatives["two_nuisance"])
    values["support_only"] = log_density(support, ship_support) - log_density(support, other_support)
    return values, moved


def frames(api, data, project, days, scope, fit):
    result = {}
    for day in days:
        bank = read_bank(api, data, day, scope)
        np.testing.assert_array_equal(bank.calls, api.original(data, day, scope))
        if day in api.EARLY:
            refs, grid = api.references(project, data, day)
            graph, _ = api.scene(bank.calls, api.sphere(bank.calls, grid), refs)
        else:
            origin = api.audit.origin(data, day, api.original(data, day, "full"))
            truth = api.audit.references(project, data, day, origin)[scope]
            graph = api.scene_for(bank.calls, truth, origin)
        values, moved = unscaled(bank, day, fit)
        result[day] = graph, bank, values, moved
    return result


def order(data, arm, width, scales, *, only_common=False):
    ranked = {}
    for day, (graph, bank, evidence, moved) in data.items():
        calls = bank.calls[bank.valid & moved if only_common else slice(None)].copy()
        if arm != "original" and width:
            v = evidence[arm]
            center, spread = scales[arm]
            offset = width * np.tanh((v - center) / spread)
            if only_common:
                calls[:, 0] += offset[bank.valid & moved]
            else:
                calls[bank.valid, 0] += offset[bank.valid]
        ranked[day] = [row[:2] for row in graph.mark(calls)]
    return ranked


def prefix(rows, required, maximum_extra=None, caught_precision=False):
    ranked = sorted((row for date in rows.values() for row in date), key=lambda row: -row[0])
    scores = np.asarray([x[0] for x in ranked])
    labels = np.asarray([x[1] for x in ranked])
    endpoints = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    ships = np.cumsum(labels == "tp")[endpoints]
    extra = np.cumsum(np.isin(labels, EXTRA_ROLES))[endpoints]
    if maximum_extra is None:
        choices = np.flatnonzero(ships >= required)
        return None if not len(choices) else float(scores[endpoints[choices[0]]])
    eligible = (extra <= maximum_extra) & (ships > 0)
    if caught_precision:
        eligible &= ships >= 9 * extra
    choices = np.flatnonzero(eligible)
    return None if not len(choices) else float(scores[endpoints[choices[np.argmax(ships[choices])]]])


def calibration(api, early, training, ordinary_locks):
    s = api.earlier_score
    n, area = api.EXPECTED_TRAIN_AND_LOCK
    vals = {arm: np.concatenate([v[arm][b.valid & (b.calls[:, 0] >= api.RD_CUT)] for _, b, v, _ in early.values()])
            for arm in BRANCHES if arm != "original"}
    scales = {arm: [float(item) for item in standardizer(values)] for arm, values in vals.items()}
    picks = {}
    base = s.snapshot(order(early, "original", 0., scales), api.RD_CUT, n, area)
    targets = {day: x["tp"] for day, x in base["days"].items()}
    assert list(targets.values()) == [22, 49]
    for arm in BRANCHES:
        high_options, strict_options = [], []
        for width in ((0.,) if arm == "original" else WIDTHS):
            rows = order(early, arm, width, scales)
            high = api.RD_CUT if width == 0 else min(prefix({day: rows[day]}, goal) for day, goal in targets.items())
            strict = float(ordinary_locks["cal_strict"]) if width == 0 else prefix(
                rows, 1, maximum_extra=int(area / 1000.), caught_precision=True)
            for entries, point in ((high_options, high), (strict_options, strict)):
                if point is not None:
                    entries.append(dict(width=width, metrics=s.snapshot(rows, point, n, area)))
        picks[arm] = dict(high=min(high_options, key=lambda r: (r["metrics"]["fp"], r["width"])),
                          strict=min(strict_options, key=lambda r: (-r["metrics"]["tp"], r["metrics"]["fp"], r["width"])),
                          all_high_widths=high_options, all_strict_widths=strict_options)
    return dict(calibration_ships=n, calibration_area_km2=area, targets=targets, arms=picks, scales=scales,
                training=training, late_read_before_lock=False, formal_confirmation_scored=False)


def diagnostics(api, rows, n, area, target):
    s = api.earlier_score
    return dict(same_recall=s.snapshot(rows, prefix(rows, target), n, area),
                at_area_budget=s.snapshot(rows, prefix(rows, 1, int(area / 1000)), n, area),
                at_area_budget_and_precision=s.snapshot(rows, prefix(rows, 1, int(area / 1000), True), n, area))


def evaluate(api, packs, scope, lock):
    area, n = api.SCOPES[scope]
    target = int(np.ceil(.8 * n))
    s, scales = api.earlier_score, lock["scales"]
    report = {}
    for arm, plan in lock["arms"].items():
        high = order(packs, arm, plan["high"]["width"], scales)
        strict = order(packs, arm, plan["strict"]["width"], scales)
        fixed = {}
        for width in (.5, 1.):
            real = order(packs, arm, width, scales)
            fixed[str(width)] = dict(at_original_cut=s.snapshot(real, api.RD_CUT, n, area),
                                     **diagnostics(api, real, n, area, target))
        report[arm] = dict(july_high=s.snapshot(high, plan["high"]["metrics"]["threshold"], n, area),
                           july_strict=s.snapshot(strict, plan["strict"]["metrics"]["threshold"], n, area),
                           locked_scale_retro=diagnostics(api, strict, n, area, target), fixed_width=fixed)
    supports = {d: dict(all=len(b.calls), common_measurement=int(b.valid.sum()), spatial_controls=int(v.sum()),
                        original_high=int((b.calls[:, 0] >= api.RD_CUT).sum()),
                        original_high_with_physics=int((b.valid & (b.calls[:, 0] >= api.RD_CUT)).sum()),
                        original_high_with_shifted_comparison=int((v & (b.calls[:, 0] >= api.RD_CUT)).sum()))
                for d, (_, b, _, v) in packs.items()}
    raw_common = order(packs, "original", .5, scales, only_common=True)
    possible = sum(label == "tp" for rows in raw_common.values() for _, label in rows)
    common_target = int(np.ceil(.8 * possible))
    conditional = {arm: diagnostics(api, order(packs, arm, .5, scales, only_common=True), n, area, common_target)
                   for arm in BRANCHES} if common_target else {}
    return dict(area=area, ship_count=n, separate_support=supports, results=report,
                on_shift_matched_support=dict(ship_matches_available=possible, matched_target=common_target,
                                              comparisons=conditional))


def serialize(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def emit(path, obj, verify):
    blob = serialize(obj)
    if verify:
        if path.read_bytes() != blob:
            raise ValueError(f"Failed byte-identical replay for {path.name}")
    else:
        path.write_bytes(blob)
    return sha256(blob).hexdigest()


def run(data, project, verify=False):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(PUBLIC / "west_balanced_pair_rank"), str(project), str(project / "tools_local"),
                    str(project / "power_rd_projection"), str(project / "local_rd_input")]
    import run_pair as api

    fit = train(api, data, project)
    early = frames(api, data, project, api.EARLY, "full", fit)
    ordinary_locks = api.audit.read(PUBLIC / "paired_dense_teacher" / "thresholds.json")["locks"]["ordinary"]
    lock = calibration(api, early, fit[-1], ordinary_locks)
    lock["protocol_sha256"] = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    lock_hash = emit(HERE / "lock.json", lock, verify)
    late = {scope: evaluate(api, frames(api, data, project, api.LATE, scope, fit), scope, lock)
            for scope in api.SCOPES}
    baseline = late["full"]["results"]["original"]
    assert (baseline["july_high"]["tp"], baseline["july_high"]["fp"]) == (136, 631)
    assert (baseline["fixed_width"]["0.5"]["same_recall"]["tp"],
            baseline["fixed_width"]["0.5"]["same_recall"]["fp"]) == (132, 370)
    result_hash = emit(HERE / "results.json", dict(lock_sha256=lock_hash, scopes=late,
                       formal_confirmation_scored=False), verify)
    if verify:
        emit(HERE / "verification.json", dict(byte_exact={"lock.json": lock_hash, "results.json": result_hash},
                                             formal_confirmation_scored=False), False)
    print(lock_hash, result_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.data, args.project, args.verify)
