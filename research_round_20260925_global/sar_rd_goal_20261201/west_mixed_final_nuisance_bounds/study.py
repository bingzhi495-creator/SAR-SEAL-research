"""Partially identify nuisance strata after the lower mixed West Africa replay."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200824", "20200910")
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
NO_SHIP_EDGE = ("explicit_nonship", "unmatched", "ignored")
SOURCES = {
    "replay": "west_mixed_three_look_replay/results.json",
    "spectral": "west_mixed_32x17_spectral/results.json",
    "depth": "west_mixed_bathymetry_recheck/results.json",
    "facility": "west_mixed133_overlap_counterfactual/receipt.json",
    "canonical_capacity": "west_mixed_canonical_recall_capacity/results.json",
}


def extents(values):
    return [min(values), max(values)]


def allocations(original, kept):
    """Preserve the identities' unknown cross-table overlap without imputing any row."""
    if not 0 <= kept <= sum(original):
        raise ValueError("Invalid subset count")
    removed = sum(original) - kept
    states = []
    for removed_per_stratum in product(*(range(min(removed, n) + 1) for n in original)):
        if sum(removed_per_stratum) == removed:
            states.append(tuple(n - r for n, r in zip(original, removed_per_stratum, strict=True)))
    return states


def verify_small_sets():
    hit = 0
    for base in product(range(3), repeat=4):
        explicit_tags = [j for j, n in enumerate(base) for _ in range(n)]
        brute = [set() for _ in range(len(explicit_tags) + 1)]
        for take in product((False, True), repeat=len(explicit_tags)):
            keep = tuple(sum(active and tag == v for active, tag in zip(take, explicit_tags, strict=True)) for v in range(4))
            brute[sum(take)].add(keep)
        for n, expected in enumerate(brute):
            if set(allocations(base, n)) != expected:
                raise ValueError("Grouped bounds disagreed with independently enumerated row subsets")
            hit += 1
    return hit


def as_full(source):
    return {k: source.get(k, 0) for k in ROLES}


def check_deletion_accounting(replay, spectral, short_name):
    scope, arm, rule = {"spectral_equal_5": ("common_32_and_64x33", "zero", "0.05"),
                        "average_fixed": ("32_without_64x33", "average", "fixed")}[short_name]
    short = spectral["policies"][scope]["results"][arm]["by_day"]
    scenario = replay["scenarios"]["two_later"]
    fixed = scenario["scored"]["real"]["hard"][short_name]
    audit = {}
    for day in DAYS:
        parent = as_full(replay["parent"]["days"][day])
        repeat = as_full(scenario["by_day"][day]["real"]["hard"])
        raw = as_full(short[day]["removed_by_original_role"][rule])
        final = as_full(fixed["point"]["days"][day])
        if any(final[role] != parent[role] - repeat[role] - raw[role] for role in NO_SHIP_EDGE):
            raise ValueError("No-ship-edge roles must close after the two disjoint removal arms")
        if sum(final.values()) != sum(parent.values()) - sum(repeat.values()) - sum(raw.values()):
            raise ValueError("Total retained alerts do not match the two original role removal ledgers")
        if final["tp"] != parent["tp"] - fixed["identity"][day]["lost"] + fixed["identity"][day]["gained"]:
            raise ValueError("Matched ship identity ledger does not close")
        audit[day] = {"parent": parent, "after_replay": final, "replay_removed_same_track": repeat,
                      "replay_removed_short_spectrum": raw}
    return fixed, audit


def strata(depth, facility, left):
    results = {}
    pools = []
    for day, receipt in left.items():
        d = depth["by_day"][day]
        if as_full(d["total"]) != receipt["parent"]:
            raise ValueError("Two ordinary studies do not share the exact preceding candidate ledger")
        n = d["total"]["explicit_nonship"]
        outside = d["outside_facility_by_role"]["explicit_nonship"]
        bins = d["layers"]["outside_facility_native"]["native"]["explicit_nonship"]
        if sum(bins.values()) != outside:
            raise ValueError("Published outside-facility depth bins omit an explicit nonship")
        i = n - outside
        coh_lo, coh_hi = facility["additional_local_rejections_on_surviving_rows_by_day_and_location"]["later_historical"][day]["site50"]["explicit_nonship"]
        if not 0 <= coh_lo == coh_hi <= i:
            raise ValueError("Expected a count of actual extra facility/coherence support within the typed parent group")
        common = d["layers"]["outside_facility_common"]["native"]["explicit_nonship"].get("1", 0)
        shallow = bins.get("1", 0)
        base = (coh_lo, i - coh_lo, common, shallow - common, outside - shallow)
        if min(base) < 0:
            raise ValueError("Nested site and depth strata disagree")
        options = allocations(base, receipt["after_replay"]["explicit_nonship"])
        pools.append(options)
        results[day] = summarize(options)
    pooled = [tuple(a + b for a, b in zip(*choices, strict=True)) for choices in product(*pools)]
    return {"by_day": results, "pooled": summarize(pooled), "compatible_grouped_allocations": len(pooled)}


def summarize(options):
    return {
        "facility_50m": extents([a + b for a, b, _, _, _ in options]),
        "facility_50m_and_actual_original_coherence": extents([a for a, *_ in options]),
        "facility_50m_outside_actual_original_coherence": extents([b for _, b, *_ in options]),
        "outside_facility_shallow": extents([c + d for _, _, c, d, _ in options]),
        "outside_facility_shallow_common_all_offsets": extents([c for _, _, c, _, _ in options]),
        "outside_facility_shallow_without_common_offsets": extents([d for _, _, _, d, _ in options]),
        "neither_facility_nor_outside_shallow": extents([e for _, _, _, _, e in options]),
        "remain_after_ideal_facility_and_common_shallow_nonship_removal": extents([d + e for _, _, _, d, e in options]),
        "remain_after_ideal_facility_coherence_nonship_removal": extents([b + c + d + e for _, b, c, d, e in options]),
    }


def depth_collision(depth, outcome, target):
    result = {}
    for arm in ("native", "east", "west"):
        case, = [x for x in depth["threshold_diagnostic"][arm] if x["depth_cut_m"] == -25]
        room = sum(case["point"]["breakdown"].get(k, 0) for k in ("tp", "duplicate"))
        forced = max(0, outcome["tp"] - room)
        result[arm] = {"complete_parent_tally_after_same_mask": case["point"]["breakdown"],
                       "upper_ship_matches_after_applying_mask_to_existing_replay": room,
                       "minimum_previously_matched_identities_lost": forced,
                       "can_keep_80pct_with_existing_rows_even_after_perfect_assignment": room >= target}
    return result


def run():
    raw = {name: (PUBLIC / source).read_bytes() for name, source in SOURCES.items()}
    source = {name: json.loads(content) for name, content in raw.items()}
    replay, depth, facility = (source[name] for name in ("replay", "depth", "facility"))
    if replay["parent"] != depth["baseline"] or replay["parent"] != source["canonical_capacity"]["baseline"]:
        raise ValueError("All published studies must trace to the identical mixed parent")
    denominator = source["canonical_capacity"]["reference_ships"]
    target = (4 * denominator + 4) // 5
    budget = int(source["canonical_capacity"]["area_km2"] / 1000)
    entries = {}
    for policy, expected in (("spectral_equal_5", (132, 174, 25)), ("average_fixed", (132, 178, 25))):
        fixed, book = check_deletion_accounting(replay, source["spectral"], policy)
        point = fixed["point"]
        if (point["tp"], point["fp"], point["breakdown"]["explicit_nonship"]) != expected:
            raise ValueError("Unexpected published mixed point")
        bounds = strata(depth, facility, book)
        # This removes only rows whose independent classification as nonship is already given.
        safe_ideal = bounds["pooled"]["remain_after_ideal_facility_and_common_shallow_nonship_removal"]
        rest = point["fp"] - point["breakdown"]["explicit_nonship"]
        corrected = [rest + x for x in safe_ideal]
        entries[policy] = {"point": point, "role_accounting": book, "known_nonship_strata": bounds,
                           "after_ideal_site_and_common_depth_nonship_only_removal": {"remaining_charged": corrected,
                               "known_nonship_and_duplicate_floor": safe_ideal[0] + point["breakdown"]["duplicate"]},
                           "after_ideal_removal_of_all_known_nonships": {"remaining_charged": rest,
                               "minimum_charged_additional_reduction_for_area_budget": rest - budget},
                           "same_mask_ship_capacity_bound": depth_collision(depth, point, target)}
    return {"sources": {name: {"relative": SOURCES[name], "sha256": sha256(content).hexdigest()} for name, content in raw.items()},
            "reference_ships": denominator, "min_hits_80pct": target, "maximum_area_charged": budget,
            "exact_ordinary_aggregate_scope": True, "synthetic_exact_bound_checks": verify_small_sets(),
            "added_image_bytes": 0, "individual_candidate_rows_accessed": 0, "new_training": 0, "formal_scoring_area_km2": 0,
            "comparison": entries}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
