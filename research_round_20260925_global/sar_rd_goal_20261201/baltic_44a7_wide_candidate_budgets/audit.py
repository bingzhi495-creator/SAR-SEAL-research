import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
RADII = ("120", "200", "240")
EXPECTED_DATE = "20241026"
INPUTS = {
    "union": "scandinavia_candidate_union/results_20241026.json",
    "subcell": "october_subcell_sampling/results.json",
    "prefix_check": "october_subcell_sampling/verification.json",
    "all_positive": "october_external_proposal_order/results.json",
    "motion": "october_fixed_alarm_motion/results.json",
    "route": "denmark_route_footprint/results_20241026.json",
    "coverage": "interburst_coverage_audit/coverage.json",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_matches(rows, count, reference_count):
    matches = {}
    for radius in RADII:
        row = rows[radius]
        require(row["matches"] + row["misses"] == reference_count, "Reference counts differ")
        require(row["matches"] + row["unassociated"] == count, "Alarm counts differ")
        matches[radius] = row["matches"]
    require(sorted(matches.values()) == list(matches.values()), "Match counts decrease with radius")
    return matches


def candidate_arm(branch, prefix, reference_count, target):
    output = {}
    for point in ("low", "medium", "all"):
        row = branch[point]
        output[point] = {
            "alarms": row["alarms"],
            "matched": checked_matches(row["by_association_radius_m"], row["alarms"], reference_count),
        }
    all_matches = output["all"]["matched"]
    medium_matches = output["medium"]["matched"]
    extra = {}
    for radius in RADII:
        require(output["low"]["matched"][radius] <= medium_matches[radius] <= all_matches[radius],
                "Prefix match count exceeds a superset")
        extra[radius] = {
            "additional_match_capacity_outside_top_280": all_matches[radius] - medium_matches[radius],
            "minimum_additional_matches_needed_beyond_top_280": target - medium_matches[radius],
        }
    for radius, first_count in prefix.items():
        require((first_count is None) == (all_matches[radius] < target), "Prefix attainability differs")
        if first_count is not None:
            require(output["medium"]["alarms"] < first_count <= output["all"]["alarms"],
                    "Retrospective prefix outside its admitted limits")
            extra[radius]["first_retrospective_prefix_for_target"] = first_count
            extra[radius]["first_prefix_multiple_of_280"] = first_count / output["medium"]["alarms"]
    output["capacity_and_required_rank_improvement"] = extra
    return output


def motion_bounds(motion):
    arm = motion["results"]["contrast_four_power_mean"]
    fixed = arm["fixed_120m_apparent_pair_56"]
    working = arm["working_points"]["56"]
    largest_normal = fixed["metrics"]["ground_normal_abs_m"]["max"]
    ground_distance = fixed["metrics"]["ground_distance_m"]
    output = {}
    for radius in RADII:
        metres = int(radius)
        row = working[radius]
        require(fixed["same_pair_ground_within_m"][radius] <= row["ground"], "Inconsistent ground matching")
        require(fixed["matched"] == row["apparent"] == ground_distance["n"], "Fixed pairs mismatch")
        require(largest_normal < metres and metres < ground_distance["median"], "Motion bound needs revision")
        output[radius] = {
            "same_pair_ground_matches": fixed["same_pair_ground_within_m"][radius],
            "ais_supplied_apparent_matches": row["apparent"],
            "velocity_reversed_matches": row["reverse"],
            "velocity_permutations": len(row["permuted_counts"]),
            "velocity_permutation_maximum_matches": max(row["permuted_counts"]),
            "minimum_correction_cap_to_reach_every_fixed_pair_m": ground_distance["max"] - metres,
            "cap_below_which_at_least_half_the_fixed_pairs_cannot_reach_m": ground_distance["median"] - metres,
            "sufficient_uniform_tangent_residual_m_if_normal_is_preserved": math.sqrt(metres**2 - largest_normal**2),
        }
    return {"fixed_pairs": fixed["matched"], "maximum_fixed_ground_normal_residual_m": largest_normal, "by_radius_m": output}


def route_cost(arm, reference_count):
    footprints = arm["radii_m"]["600"]["footprints"]
    selected = {}
    for prefix in ("280", "560", "883"):
        row = footprints[prefix]
        require(row["clipped_polygon_reference_count"] == row["geometric_references_covered"] <= reference_count,
                "Footprint count differs from its independent recount")
        selected[prefix] = {key: row[key] for key in (
            "geometric_references_covered", "ground_union_km2", "ground_area_fraction", "selected_native_centers")}
    base = selected["280"]
    increments = {}
    for prefix in ("560", "883"):
        increments[prefix] = {key: selected[prefix][key] - base[key] for key in (
            "geometric_references_covered", "ground_union_km2", "selected_native_centers")}
    return {"prefixes": selected, "increment_from_top_280": increments}


def compute():
    data = {}
    sources = {}
    for name, relative_path in INPUTS.items():
        contents = (HERE.parent / relative_path).read_bytes()
        data[name] = json.loads(contents)
        sources[relative_path] = hashlib.sha256(contents).hexdigest()

    union = data["union"]
    motion = data["motion"]
    subcell = data["subcell"]
    prefix_check = data["prefix_check"]
    external = data["all_positive"]
    route = data["route"]
    coverage = data["coverage"]["dates"][EXPECTED_DATE]
    cohort = motion["cohort"]
    reference_count = union["reference_count"]
    require(all(date.replace("-", "") == EXPECTED_DATE for date in (
        union["date"], external["date"], prefix_check["date"], route["acquisition"])), "Unexpected acquisition")
    require(all(count == reference_count for count in (
        subcell["references"], prefix_check["reference_count"], external["reference"], motion["references"],
        route["known_broadcast_vessels"], coverage["known_qualified_references"], cohort["unique_inside_actual"])),
        "Common historical reference counts differ")
    coverage_km2 = union["area_km2"]
    require(all(math.isclose(coverage_km2, other, rel_tol=0, abs_tol=1e-8) for other in (
        subcell["area_km2"], route["exposure_projected_km2"], coverage["regular_searched_union_km2"])),
        "Searched area differs")
    require(not motion["formal_confirmation_scored"] and motion["whole_sea_precision"] is None
            and external["true_false_alarm_density"] is None, "Scope changed")
    target = math.ceil(4 * reference_count / 5)
    require(target == route["known_target_80pct"], "Target count differs")
    repeat_count = cohort["unique_seen_in_multiple_actual"]
    require(reference_count + repeat_count == cohort["inside_actual_pairs"] == coverage["published_reference_burst_contacts"]
            and repeat_count == coverage["max_known_references_with_two_admitted_contacts"]
            and coverage["area_at_least_three_bursts_km2"] == 0, "Burst multiplicity does not close")
    union_arm = union["scores"]["union_after"]
    original = checked_matches(union_arm, union_arm["total"], reference_count)
    for radius in RADII:
        require(original[radius] == union_arm[radius]["simultaneously_feasible_with_240m_suppression"],
                "Historical union suppression reduces the match capacity")
    prefix = prefix_check["retrospective_first_ranked_alert_prefix_to_match_12_of_14"]
    area_allowance = math.floor(coverage_km2 / 1000)
    return {
        "date": "2024-10-26",
        "qualified_broadcast_references": reference_count,
        "searched_area_km2": coverage_km2,
        "scope": "Retrospective arithmetic from ordinary aggregates for one acquisition. Arms use different proposals and are not independent acquisitions. No new labels, waveforms or final scores.",
        "ordinary_input_sha256": sources,
        "minimum_matches_for_80_percent_of_known": target,
        "original_classic_cnn_union": {"all_alarms": union_arm["total"], "matched": original},
        "expanded_pools": {
            "measured_60m_subpoint_3": candidate_arm(subcell["modes"]["subpoint_3"], prefix["subpoint_3"], reference_count, target),
            "coarse_all_positive_z": candidate_arm(external["counts"]["all_positive"], prefix["previous_coarse_all_positive"], reference_count, target),
        },
        "multiplicity": {
            "known_references_admitted_in_two_bursts": repeat_count,
            "known_references_admitted_in_one_burst": reference_count - repeat_count,
            "maximum_recall_if_two_bursts_required": repeat_count / reference_count,
            "minimum_single_look_matches_needed_for_80_percent": target - repeat_count,
            "two_burst_area_km2": coverage["area_at_least_two_distinct_bursts_km2"],
            "two_burst_area_fraction": coverage["fraction_with_at_least_two_distinct_bursts"],
        },
        "balanced_union_600m_geometry": route_cost(route["arms"]["balanced_union"], reference_count),
        "same_56_alarm_posthoc_ais_motion": motion_bounds(motion),
        "conditional_alarm_budgets_if_eligible_exposure_and_all_identities_available": {
            "extra_allowance_from_area_alone": area_allowance,
            "by_true_detections": {
                str(tp): {"joint_extra_max": min(tp // 9, area_allowance),
                          "joint_total_max": tp + min(tp // 9, area_allowance)}
                for tp in range(target, reference_count + 1)
            },
            "maximum_true_population_consistent_with_80_percent_given_12_true_detections": 5 * target // 4,
        },
        "formal_eligible_area_added_km2": 0,
        "true_whole_sea_precision": None,
        "true_false_alarm_density": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recompute and compare the stored aggregate")
    options = parser.parse_args()
    target = HERE / "results.json"
    output = json.dumps(compute(), ensure_ascii=False, indent=2) + "\n"
    if options.verify:
        require(target.read_text(encoding="utf-8") == output, "Stored aggregate differs from independent recomputation")
        print("Verified all seven ordinary inputs and the complete recomputation.")
    else:
        target.write_text(output, encoding="utf-8")
        print(target)


if __name__ == "__main__":
    main()
