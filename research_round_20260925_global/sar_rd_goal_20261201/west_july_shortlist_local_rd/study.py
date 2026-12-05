"""Blindly rank original July proposal complements using native 64-by-17 windows."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "west_july_polar_proposal_complement"
spec = spec_from_file_location("july_proposal_source", PARENT / "study.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
from vh_reader import measure

ARMS = ("real_single_union", "displaced_union", "original_low")
METHODS = ("old_rank", "one_cell_same_frequency", "pool3_same_frequency",
           "pool3_shifted_frequency", "pool3_full_frequency")
BUDGETS = (1, 3, 12, 32, 64)
LANE = "near_old_pool"


def local_scores(db):
    """Use the fixed target track/guard layout independently of all references."""
    power = np.power(10., 2.4 * np.asarray(db, dtype=np.float64))
    guard = np.concatenate((power[:, :, :4], power[:, :, 13:]), axis=2)
    os_background = np.sort(guard, axis=2)[:, :, 5]
    one = power[:, :, 7:10].max(axis=2)
    pool = uniform_filter1d(power, 3, axis=1, mode="wrap")
    pool = uniform_filter1d(pool, 3, axis=2, mode="nearest")[:, :, 7:10].max(axis=2)
    pooled_background = uniform_filter1d(os_background, 3, axis=1, mode="wrap")
    offset_background = np.roll(pooled_background, -8, axis=1)
    whole_background = np.quantile(guard, .75, axis=(1, 2))[:, None]
    ratios = (one / os_background, pool / pooled_background, pool / offset_background,
              pool / whole_background)
    return np.column_stack([10. * np.log10(ratio.max(axis=1)) for ratio in ratios])


def list_fingerprint(calls):
    return sha256(np.asarray(calls[:, 1:], dtype="<i8").tobytes()).hexdigest()


def prepare(r, project, data, day, upstream):
    baseline, lanes, old_support, _, facts = prior.prepare(
        r, project, data, day, upstream["original_cutoffs"]["raw_high"])
    if json.loads(json.dumps(facts)) != upstream["by_day"][day]:
        raise ValueError("Published proposal and initial support counts changed")
    original = {name: lanes[LANE][name] for name in ARMS}
    positions = prior.unique(np.vstack(tuple(original.values())))[:, 1:]
    waves = measure(r, project, data, day, positions, pulses=64, columns=17)
    valid = np.isfinite(waves).all(axis=(1, 2))
    physical = local_scores(waves[valid])
    np.testing.assert_equal(np.isfinite(physical).all(), True)
    indices = {tuple(pos): i for i, pos in enumerate(positions[valid])}
    scored, full_capacity_input = {}, {}
    for arm, pool in original.items():
        keep = np.fromiter((tuple(pos) in indices for pos in pool[:, 1:]), dtype=bool)
        if not all(tuple(p) in indices for p in old_support[LANE][arm][:, 1:]):
            raise ValueError("Previously verified physical shortlist lost support")
        use = pool[keep]
        row = np.asarray([indices[tuple(p)] for p in use[:, 1:]])
        arm_scores = np.column_stack((use[:, 0], physical[row]))
        full_capacity_input[arm] = use
        scored[arm] = {}
        for j, name in enumerate(METHODS):
            ranked = np.column_stack((arm_scores[:, j], use[:, 1:]))
            scored[arm][name] = prior.spread(prior.ordered(ranked), max(BUDGETS))
    if any(len(rows) != max(BUDGETS) for methods in scored.values() for rows in methods.values()):
        raise ValueError("Need identical 64-row post-suppression proposal budgets")
    receipt = dict(unique_positions=len(positions), verified_short_windows=int(valid.sum()),
                   branches={arm: dict(archive=len(original[arm]), measured=len(full_capacity_input[arm]),
                                       checks={name: list_fingerprint(ranked)
                                               for name, ranked in scored[arm].items()})
                             for arm in ARMS})
    print(day, "unique and measured", receipt["unique_positions"], receipt["verified_short_windows"], flush=True)
    return baseline, original, full_capacity_input, scored, receipt


def score_day(r, project, data, day, package, cuts):
    baseline, archive, measured, methods, _ = package
    table = prior.unique(np.vstack((baseline, *archive.values())))
    refs, grid = r.engine.references(project, data, day)
    graph, _ = r.engine.scene(table, r.engine.sphere(table, grid), refs)
    old_targets = graph.potential(prior.neighbor_slots(graph, baseline))
    starts = {name: baseline[baseline[:, 0] >= cut] for name, cut in cuts.items()}
    starting_roles = {name: dict(Counter(x[1] for x in graph.mark(calls))) for name, calls in starts.items()}
    output = {}
    for arm, variants in methods.items():
        output[arm] = {}
        for method, ranked in variants.items():
            output[arm][method] = {
                count: {name: prior.append(graph, calls, ranked[:count], old_targets)
                        for name, calls in starts.items()} for count in BUDGETS}
    geometry = {arm: {"whole_archive": prior.new_peak_geometry(graph, baseline, archive[arm], old_targets),
                      "measured_archive": prior.new_peak_geometry(graph, baseline, measured[arm], old_targets),
                      "first_64": {method: prior.new_peak_geometry(graph, baseline, shortlist, old_targets)
                                   for method, shortlist in methods[arm].items()}}
                for arm in ARMS}
    return dict(starting_roles=starting_roles, append=output, geometry=geometry,
                reference_ships=len(graph.ship_ids),
                original_geometry=prior.new_peak_geometry(graph, baseline, baseline[:0], old_targets))


def duplicate_entry(day_result, arm, method, q, start):
    return day_result["append"][arm][method][q][start]


def aggregate(outputs, packages):
    starting = {}
    for start in ("raw_high", "raw_strict"):
        all_roles = sum((Counter(value["starting_roles"][start]) for value in outputs.values()), Counter())
        starting[start] = dict(matches=all_roles["tp"], charged=sum(all_roles[k] for k in prior.EXTRAS))
    if (starting["raw_high"], starting["raw_strict"]) != (dict(matches=71, charged=316),
                                                          dict(matches=2, charged=0)):
        raise ValueError("Original July workpoints changed")
    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for method in METHODS:
            # Raw-list prior scores have different domain lengths. Cross-date singletons
            # are only defined for the common physical contrasts in dB.
            use = max(prior.DAYS, key=lambda day: packages[day][3][arm][method][0, 0])
            report = {}
            for start, baseline in starting.items():
                instances = {int(q): [duplicate_entry(d, arm, method, q, start)
                                      for d in outputs.values()] for q in BUDGETS}
                if method != "old_rank":
                    instances["one_across_both"] = [duplicate_entry(outputs[use], arm, method, 1, start)]
                report[start] = {}
                for q, rows in instances.items():
                    roles = sum((Counter(row["added_roles"]) for row in rows), Counter())
                    ships = baseline["matches"] + roles["tp"]
                    extras = baseline["charged"] + sum(roles[k] for k in prior.EXTRAS)
                    report[start][str(q)] = dict(augmented_matches=ships, augmented_charged=extras,
                                                 added_roles=dict(roles), added_queries=sum(roles.values()),
                                                 added_prior_unreachable=sum(row["added_prior_unreachable_matches"]
                                                                            for row in rows),
                                                 accepted=ships>=71 and extras<=1 and ships>=9*extras)
            summary[arm][method] = report
    return summary


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(prior.PUBLIC / "rd_native_spectral_filter" / "rd_filter.py")))
    upstream = prior.read(PARENT / "lock.json")
    packs = {day: prepare(r, project, data, day, upstream) for day in prior.DAYS}
    lock = output / "lock.json"
    prior.write(lock, dict(protocol_sha256=prior.sha(HERE / "PROTOCOL_ZH.md"),
                           upstream_lock_sha256=prior.sha(PARENT / "lock.json"),
                           original_cutoffs=upstream["original_cutoffs"],
                           by_day={d: p[-1] for d, p in packs.items()},
                           labels_used_for_candidate_order=False, late_read=False,
                           formal_confirmation_scored=False))
    print("Native candidate ranking and support locked before July reference scoring.", flush=True)
    by_day = {day: score_day(r, project, data, day, pack, upstream["original_cutoffs"])
              for day, pack in packs.items()}
    ships = sum(row["reference_ships"] for row in by_day.values())
    original = sum(row["original_geometry"]["maximum_matches"] for row in by_day.values())
    if ships != 88 or original != 80:
        raise ValueError("Published reference pool changed")
    summary = aggregate(by_day, packs)
    for arm, views in summary.items():
        print(arm, {m: {q: v["raw_high"][q]["added_roles"] for q in ("1", "12", "64")}
                    for m, v in views.items()}, flush=True)
    prior.write(output / "results.json", dict(
        lock_sha256=prior.sha(lock), reference_ships=ships, area_km2=1230.6768,
        original_geometry=original, by_day=by_day, budgets_and_roles=summary,
        formal_confirmation_scored=False, new_model_training_executed=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in files):
        raise ValueError("Use --verify when original receipts exist")
    with TemporaryDirectory(prefix="west_shortlist_local_", dir=args.data) as scratch:
        work = Path(scratch)
        run(args.project, args.data, work)
        if args.verify:
            if any((HERE / name).read_bytes() != (work / name).read_bytes() for name in files):
                raise ValueError("Independent replay changed an aggregate")
            prior.write(HERE / "verification.json", dict(
                byte_exact={name: prior.sha(work / name) for name in files},
                formal_confirmation_scored=False))
        else:
            for name in files:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
