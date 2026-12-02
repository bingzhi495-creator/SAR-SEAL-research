"""Bound any rescorer on measured support when unmeasured candidates keep original logits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "rd_envelope_ceiling"))
from audit_ceiling import associations, evaluator, max_assign

DAYS = ("20200824", "20200910")
SCOPES = {"full_supported": "full", "external_supported": "sub"}
MODELS = ("only_suppression", "scores_free")
BLOCK_CELLS = (128, 256)


def read_inputs(data, include_long):
    evaluator.scan.geolibs()
    found = {s: {} for s in SCOPES}
    names = {"single_path_256": "west_disjoint_consensus_rank", "stencil_64": "west_pulse_mamba"}
    if include_long:
        names["stencil_256"] = "west_long_pulse_mamba"
    for day in DAYS:
        refs, aff, inv = evaluator.reference_sets(day, data)
        for scope, prefix in SCOPES.items():
            support = {}
            original = None
            for name, folder in names.items():
                with np.load(data / folder / f"{day}_features.npz", allow_pickle=False) as grid:
                    calls = grid[prefix + "_calls"]
                    mask = grid[prefix + "_measured"]
                    nominal = grid[prefix + "_nominal"]
                if original is None:
                    original = calls
                np.testing.assert_array_equal(original, calls)
                assert mask.dtype == bool and nominal.dtype == bool and len(mask) == len(calls)
                assert not np.any(nominal & ~mask)
                support[name] = mask
                if name != "stencil_64":
                    support[name + "_nominal"] = nominal
            assert original is not None
            support["all_columns_changeable"] = np.ones(len(original), bool)
            support["original_unmodified"] = np.zeros(len(original), bool)
            assert not np.any(support["stencil_64"] & ~support["single_path_256"])
            if include_long:
                assert not np.any(support["stencil_256"] & ~support["stencil_64"])
            events, area = refs[scope]
            neighbors, explicit, extra = associations(original, events, aff, inv)
            ship_near = np.array([bool(v) for v in neighbors])
            assert not np.any(ship_near & extra)
            marks = evaluator.mark(original, events, aff, inv)
            np.testing.assert_array_equal(np.array([k for _, k in marks]) == "explicit_nonship", explicit)
            np.testing.assert_array_equal(np.isin([k for _, k in marks], ("explicit_nonship", "unmatched")), extra)
            found[scope][day] = dict(calls=original, mask=support, area=area, events=len(events),
                reference_roles=Counter(k for k, _ in events), neighbors=neighbors,
                explicit=explicit, unmatched=extra & ~explicit, nonship_or_unmatched=extra,
                ship_near=ship_near, marks=marks)
    return found


def matches(record, keep):
    return max_assign(np.flatnonzero(keep), record["neighbors"], record["events"])[0]


def at_threshold(record, name, threshold, mode):
    support = record["mask"][name]
    above = record["calls"][:, 0] >= threshold
    # Even the ideal model can only decide the adjustable rows. This bound gives
    # it unconstrained suppression, with optional arbitrary increases as well.
    forced = ~support & above
    possible = forced | (support & above if mode == "only_suppression" else support)
    fixed_ship = forced & record["ship_near"]
    best_forced_hits = matches(record, fixed_ship)
    duplicate_floor = int(fixed_ship.sum()) - best_forced_hits
    passed = dict(original_calls=int(above.sum()), changeable_candidates=int(support.sum()),
        forced_calls=int(forced.sum()), forced_true_candidates=int(fixed_ship.sum()),
        true_matching_upper_among_forced=best_forced_hits,
        possible_true_matches_upper=matches(record, possible),
        strict_extra_lower=dict(
            explicit_nonship=int((forced & record["explicit"]).sum()),
            unmatched=int((forced & record["unmatched"]).sum()),
            duplicate_after_best_assignment=duplicate_floor))
    passed["strict_extra_total_lower"] = sum(passed["strict_extra_lower"].values())
    return passed


def spatial_action(days, variant, threshold, budget):
    result = {}
    for width in BLOCK_CELLS:
        blocks = []
        impacted = []
        for day, x in days.items():
            score = x["calls"][:, 0]
            fall = ~x["mask"][variant] & (score >= threshold)
            bad = fall & x["nonship_or_unmatched"]
            entries = x["calls"][bad, 1:].astype(int) // width
            unique, counts = np.unique(entries, axis=0, return_counts=True)
            assert len(unique) == len(counts) and int(counts.sum()) == int(bad.sum())
            blocks.extend(counts.tolist())
            impacted.append(dict(day=day, occupied_blocks=len(counts), guaranteed_extra_in_blocks=int(bad.sum())))
        sorted_counts = np.sort(blocks)[::-1]
        total_bad = int(sorted_counts.sum())
        needed = max(total_bad - budget, 0)
        # Giving each new block the power to remove every penalized candidate
        # within it is already optimistic, independent of its coverage footprint.
        n = int(np.searchsorted(np.cumsum(sorted_counts), needed) + 1) if needed else 0
        result[str(width)] = dict(nominal_side_km=20 * width / 1_000, by_day=impacted,
            required_removals_at_least=needed, affected_blocks=len(blocks),
            minimum_whole_blocks_for_possible_budget=n)
    return result


def relaxed_threshold(days, variant, budget, extra_key):
    certain_extras = np.concatenate([x["calls"][(~x["mask"][variant]) & x[extra_key], 0]
                                     for x in days.values()])
    result = dict(possible_true_matches_upper=sum(matches(x, np.ones(len(x["calls"]), bool)) for x in days.values()),
                  threshold_strictly_above=None)
    if len(certain_extras) <= budget:
        return result
    boundary = float(np.sort(certain_extras)[::-1][budget])
    forced = sum(int(((~x["mask"][variant]) & x[extra_key] & (x["calls"][:, 0] >= boundary)).sum())
                 for x in days.values())
    assert forced > budget
    result = dict(threshold_strictly_above=boundary, guaranteed_extra_at_boundary=forced,
        possible_true_matches_upper=sum(matches(x, x["mask"][variant] | (x["calls"][:, 0] > boundary))
                                        for x in days.values()))
    return result


def summarize(scope, days, threshold):
    area = sum(x["area"] for x in days.values())
    n = sum(x["reference_roles"]["ship"] for x in days.values())
    budget = int(area // 1000)
    need = (4 * n + 4) // 5
    result = dict(measured_area_km2=area, reference_ships=n, benchmark_extra_budget=budget, minimum_match_goal=need,
                  baseline={}, variants={})
    for day, row in days.items():
        tags = Counter(k for score, k in row["marks"] if score >= threshold)
        result["baseline"][day] = dict(original_true_matches=tags["tp"], benchmark_extra=
            tags["explicit_nonship"] + tags["unmatched"] + tags["duplicate"], candidates=len(row["calls"]))
        if scope == "full_supported":
            assert (tags["tp"], result["baseline"][day]["benchmark_extra"]) == dict(
                zip(DAYS, ((36, 157), (100, 474))))[day]
    for variant in days[DAYS[0]]["mask"]:
        lock_modes = {}
        for mode in MODELS:
            by_day = {d: at_threshold(x, variant, threshold, mode) for d, x in days.items()}
            total_extra = sum(k["strict_extra_total_lower"] for k in by_day.values())
            highest = sum(k["possible_true_matches_upper"] for k in by_day.values())
            lock_modes[mode] = dict(per_acquisition=by_day,
                optimistic_known_ship_recall_upper=highest / n, possible_true_matches_upper=highest,
                minimum_extra_even_if_adjustable_candidates_are_perfect=total_extra,
                can_possibly_pass_recall_and_extra_conditions=total_extra <= budget and highest >= need)
        result["variants"][variant] = dict(at_original_lock=lock_modes,
            spatial_expansion_necessary=spatial_action(days, variant, threshold, budget),
            if_threshold_can_change=relaxed_threshold(days, variant, budget, "nonship_or_unmatched"),
            if_threshold_can_change_explicit_only=relaxed_threshold(days, variant, budget, "explicit"))
    return result


def verify_toy():
    row = dict(calls=np.column_stack(([1., 1., 1., -1., 1.], np.zeros((5,2)))),
        mask={"one": np.array([0,0,0,1,1], bool)}, ship_near=np.array([1,1,0,1,0], bool),
        explicit=np.array([0,0,1,0,0], bool), unmatched=np.array([0,0,0,0,1], bool),
        events=2, neighbors=((0,), (0,), (), (1,), ()))
    a = at_threshold(row, "one", 0., "only_suppression")
    b = at_threshold(row, "one", 0., "scores_free")
    assert a["strict_extra_total_lower"] == b["strict_extra_total_lower"] == 2
    assert a["possible_true_matches_upper"] == 1 and b["possible_true_matches_upper"] == 2


def run(data, include_long):
    verify_toy()
    locked = PUBLIC / "dense_polar_channels" / "thresholds.json"
    before = locked.read_bytes()
    threshold = json.loads(before)["locks"]["aligned"]["cal_recall80"]
    findings = {scope: summarize(scope, days, threshold) for scope, days in read_inputs(data, include_long).items()}
    assert locked.read_bytes() == before
    out = dict(old_frozen_threshold=threshold, old_lock_sha256=hashlib.sha256(before).hexdigest(),
               verified_synthetic_matching_case=True, scopes=findings, formal_confirmation="unscored")
    (HERE / "results.json").write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    for scope, result in findings.items():
        for variant, row in result["variants"].items():
            a = row["at_original_lock"]["only_suppression"]
            b = row["at_original_lock"]["scores_free"]
            print(scope, variant, a["minimum_extra_even_if_adjustable_candidates_are_perfect"],
                  a["possible_true_matches_upper"], b["possible_true_matches_upper"],
                  row["if_threshold_can_change"]["possible_true_matches_upper"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--with-long", action="store_true")
    args = cli.parse_args()
    run(args.data, args.with_long)

