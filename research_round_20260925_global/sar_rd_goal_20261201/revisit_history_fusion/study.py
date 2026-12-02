"""Replay earlier measured maritime RD scores with unchanged late candidate positions."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from temporal import fuse, historical_dates

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "older_rd_candidate_replay"))
import replay as prior

AVAILABLE = ("20200719", "20200724", "20200824")
LOCK_ORIGINAL = PUBLIC / "dense_polar_channels" / "thresholds.json"
LOCK_LEARNED = PUBLIC / "rd_low_false_rank" / "blend" / "thresholds.json"
SCOPES = {"full": "full_supported", "sub": "external_supported"}
STARTS = ("ordinary", "learned")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def save_views(report):
    for label, group in (("pooled", report["pooled"]), *report["dates"].items()):
        for scope, content in group.items():
            save(f"{label}_{scope}.json", dict(content,
                sealed_blind_sha256=report["sealed_blind_sha256"],
                formal_confirmation=report["formal_confirmation"]))


def source_banks(data):
    banks, record = {}, {}
    for day in AVAILABLE[:2]:
        banks[day], record[day] = prior.archive(data, day)
    day = AVAILABLE[-1]
    calls = prior.calls(data, day, "full")
    affine, inverse = prior.grid(day)
    footprint = prior.masks(data, day, "full")
    tree = cKDTree(np.stack([row[1] for row in prior.xyz(calls, inverse, affine)]))
    banks[day] = calls, tree, footprint, affine, inverse
    record[day] = dict(candidates_unique=len(calls), labels_loaded=False,
                       measured_sea_km2=sum(int(m.sum()) for m in footprint.values()) * .0004)
    for day, old in zip(AVAILABLE[:2], ("archive.json", "second_archive.json"), strict=True):
        expected = prior.get(prior.HERE / old)
        assert expected == record[day]
    return banks, record


def align(base, scores):
    src = np.lexsort((scores[:, 2], scores[:, 1]))
    out = np.lexsort((base[:, 2], base[:, 1]))
    np.testing.assert_array_equal(base[out, 1:], scores[src, 1:])
    return scores[src[np.argsort(out)], 0]


def rank(positions, value):
    sort = np.argsort(-value, kind="stable")
    reports = np.column_stack((value[sort], positions[sort, 1:]))
    np.testing.assert_array_equal(reports[np.argsort(sort), 1:], positions[:, 1:])
    return reports


def controls(data, target, scope, base):
    with np.load(data / "older_rd_candidate_replay" / f"both_{target}_{scope}.npz") as july:
        for arm in prior.SHIFTS:
            np.testing.assert_allclose(align(base["ordinary"], base[f"july_{arm}"]),
                align(base["ordinary"], july[arm]), atol=1e-7, rtol=0.)
    if target == prior.DATES[-1]:
        with np.load(data / "causal_august_replay" / f"{scope}.npz") as aug:
            for arm in prior.SHIFTS:
                np.testing.assert_allclose(align(base["ordinary"], base[f"august_{arm}"]),
                    align(base["ordinary"], aug[arm]), atol=1e-7, rtol=0.)


def blind_scope(data, target, scope, bank, high):
    days = historical_dates(target, AVAILABLE)
    geo = prior.grid(target)
    original = prior.calls(data, target, scope)
    suffix = "_sub" if scope == "sub" else ""
    with np.load(data / "blend" / f"{target}{suffix}_calls.npz", allow_pickle=False) as scores:
        np.testing.assert_array_equal(original, scores["ordinary"])
        learned = scores["three_quarters"]
    learned_base = align(original, learned)
    observed, changes = [], []
    for day in days:
        list_here, _, support = prior.make_scores(original, geo, bank[day], high)
        observed.append(support)
        adjustments = [original[:, 0] - align(original, list_here[name]) for name in prior.SHIFTS]
        changes.append(np.clip(np.stack(adjustments), 0., 1.))
    support = np.stack(observed)
    penalties = np.stack(changes)
    policies = fuse(penalties, support)
    output = dict(ordinary=original, learned=learned)
    july_count = sum(day.startswith("202007") for day in days)
    july_penalty = fuse(penalties[:july_count], support[:july_count])["recent"]
    august = penalties[-1] if days[-1] == "20200824" else np.zeros_like(july_penalty)
    for name, view in dict(july=july_penalty, august=august, **policies).items():
        for arm, amount in zip(prior.SHIFTS, view, strict=True):
            output[f"{name}_{arm}"] = rank(original, original[:, 0] - amount)
            if name in ("recent", "guarded"):
                output[f"learned_{name}_{arm}"] = rank(original, learned_base - amount)
    controls(data, target, scope, output)
    measured = support.sum(axis=0)
    counts = dict(candidates=len(original), by_source=dict(zip(days, map(int, support.sum(axis=1)))),
                  any_history=int((measured > 0).sum()), two_dates=int((measured >= 2).sum()),
                  single_date_only=int((measured == 1).sum()),
                  by_panel={k: dict(zip(prior.SHIFTS, map(int, (v > 0).sum(axis=1))))
                            for k, v in dict(july=july_penalty, august=august, **policies).items()})
    return output, counts


def measure_tiles(mask, row, col):
    take = np.zeros(len(row), bool)
    for r in range(int(row.min()) // 512 * 512, int(row.max()) + 1, 512):
        use_row = (row >= r) & (row < r + 512)
        for c in range(int(col.min()) // 512 * 512, int(col.max()) + 1, 512):
            tile = mask.get((r, c))
            if tile is None:
                continue
            take_here = use_row & (col >= c) & (row < r + tile.shape[0]) & (col < c + tile.shape[1])
            take[take_here] = tile[row[take_here] - r, col[take_here] - c]
    return take


def area_support(domain, current_geo, sources):
    current_affine, current_inverse = current_geo
    for _, _, _, aff, _ in sources.values():
        assert (aff.a, aff.e, aff.b, aff.d) == (20., -20., 0., 0.)
    assert (current_affine.a, current_affine.e, current_affine.b, current_affine.d) == (
        20., -20., 0., 0.)
    total = Counter()
    inside = Counter()
    triple = Counter()
    for (r, c), tile in domain.items():
        rr, cc = np.nonzero(tile)
        if not len(rr):
            continue
        centers = np.zeros(len(rr), np.uint8)
        commons = np.zeros_like(centers)
        target_x, target_y = current_affine * (cc + c + .5, rr + r + .5)
        geographic = None
        for day, (_, _, mask, aff, inverse) in sources.items():
            x, y = target_x, target_y
            if current_inverse.source_crs != inverse.source_crs:
                if geographic is None:
                    geographic = current_inverse.transform(x, y)
                x, y = inverse.transform(*geographic, direction="INVERSE")
            cols, rows = np.floor((~aff) * (x, y)).astype(np.int64)
            center = measure_tiles(mask, rows, cols)
            common = center & measure_tiles(mask, rows, cols + 30)
            common &= measure_tiles(mask, rows, cols - 30)
            centers += center
            commons += common
            inside[day] += int(center.sum())
            triple[day] += int(common.sum())
        total.update(total=len(rr), any_center=int((centers > 0).sum()),
                     any_all_three=int((commons > 0).sum()), two_all_three=int((commons >= 2).sum()))
    return dict(cells=total, area_km2={k: n * .0004 for k, n in total.items()},
                individual_center_km2={k: n * .0004 for k, n in inside.items()},
                individual_all_three_km2={k: n * .0004 for k, n in triple.items()})


def blind(data):
    (data / HERE.name).mkdir(exist_ok=True)
    bank, history = source_banks(data)
    high = prior.get(LOCK_ORIGINAL)["locks"]["aligned"]["cal_recall80"]
    lock = dict(sources=history, frozen_thresholds_sha256=dict(
        ordinary=digest(LOCK_ORIGINAL), learned=digest(LOCK_LEARNED)), dates={})
    for target in prior.DATES:
        sources = {d: bank[d] for d in historical_dates(target, AVAILABLE)}
        lock["dates"][target] = {}
        for scope in SCOPES:
            output, counts = blind_scope(data, target, scope, bank, high)
            filename = data / HERE.name / f"{target}_{scope}.npz"
            np.savez_compressed(filename, **output)
            areas = area_support(prior.masks(data, target, scope), prior.grid(target), sources)
            lock["dates"][target][scope] = dict(candidates=counts, area=areas, alarm_sha256=digest(filename))
    save("blind.json", lock)


def evaluate(data):
    lock_path = HERE / "blind.json"
    before = digest(lock_path)
    lock = prior.get(lock_path)
    point = dict(ordinary=prior.get(LOCK_ORIGINAL)["locks"]["aligned"],
                 learned=prior.get(LOCK_LEARNED)["locks"]["three_quarters"])
    assert lock["frozen_thresholds_sha256"] == dict(
        ordinary=digest(LOCK_ORIGINAL), learned=digest(LOCK_LEARNED))
    pooled = defaultdict(lambda: defaultdict(list))
    area_by = defaultdict(float)
    ships_by = defaultdict(int)
    results = {}
    for target in prior.DATES:
        refs, affine, inverse = prior.core.reference_sets(target, data)
        results[target] = {}
        for scope, source in SCOPES.items():
            truth, area = refs[source]
            filename = data / HERE.name / f"{target}_{scope}.npz"
            entry = lock["dates"][target][scope]
            assert digest(filename) == entry["alarm_sha256"]
            assert abs(area - entry["area"]["area_km2"]["total"]) < 1e-8
            roles = Counter(k for k, _ in truth)
            ships = roles["ship"]
            area_by[scope] += area
            ships_by[scope] += ships
            methods = {}
            results[target][scope] = dict(area_km2=area, roles=roles, methods=methods)
            with np.load(filename, allow_pickle=False) as models:
                for method in models.files:
                    rows = prior.core.mark(models[method], truth, affine, inverse)
                    pooled[scope][method].extend(rows)
                    family = "learned" if method.startswith("learned") else "ordinary"
                    methods[method] = prior.core.summaries(rows, ships, area, point[family])
    totals = {}
    for scope, methods in pooled.items():
        totals[scope] = dict(area_km2=area_by[scope], ships=ships_by[scope], methods={})
        for name, rows in methods.items():
            family = "learned" if name.startswith("learned") else "ordinary"
            totals[scope]["methods"][name] = prior.core.summaries(sorted(rows, reverse=True,
                key=lambda r: r[0]), ships_by[scope], area_by[scope], point[family])
    parent = prior.get(PUBLIC / "rd_low_false_rank" / "blend" / "pooled.json")
    for scope, proof in totals.items():
        for now, old in (("ordinary", "ordinary"), ("learned", "three_quarters")):
            assert proof["methods"][now] == parent[SCOPES[scope]]["models"][old]
    assert before == digest(lock_path)
    report = dict(pooled=totals, dates=results, sealed_blind_sha256=before,
                  formal_confirmation="unscored")
    save("results.json", report)
    save_views(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("blind", "evaluate"))
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    if args.phase == "blind":
        blind(args.data)
    else:
        evaluate(args.data)
