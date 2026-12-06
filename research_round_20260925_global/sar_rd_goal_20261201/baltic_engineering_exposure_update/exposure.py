"""Audit evidence and statistical exposure without pooling different detector outputs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
INPUTS = {
    "april_lock": "denmark_0674b9_groups21_24_blind_rd/prelock.json",
    "april_wave": "denmark_0674b9_groups21_24_blind_rd/blind.json",
    "april_ais": "denmark_0674b9_groups21_24_blind_rd/ais.json",
    "april_geometry_union": "denmark_0674b9_groups21_24_blind_rd/overlap_receipt.json",
    "g1_lock": "baltic_44a7_group1_blind_water/prelock.json",
    "g1_wave": "baltic_44a7_group1_blind_water/blind.json",
    "g1_ais": "baltic_44a7_group1_blind_water/ais.json",
    "g4_lock": "baltic_44a7_group4_blind_transfer/prelock.json",
    "g4_wave": "baltic_44a7_group4_blind_transfer/blind.json",
    "g4_ais": "baltic_44a7_group4_blind_transfer/ais.json",
    "poland_lock": "baltic_5996_two_group_blind/prelock.json",
    "poland_wave": "baltic_5996_two_group_blind/blind_receipt.json",
    "poland_ref": "baltic_5996_two_group_blind/reference_receipt.json",
    "poland_old_area": "baltic_5996_group31_blind_pilot/geometry_extent.json",
    "exact_44a7_scanned_union": "baltic_engineering_exposure_update/exact_danish_union.json",
    "shared_44a7_geometry": "baltic_44a7_iw3_groups1_4_reference/geometry_lock.json",
}


def dig(body):
    return sha256(body).hexdigest()


def exposure_required(n, alpha=.05):
    """km² required for a one-sided upper limit of 1 event per 1000 km²."""
    return 1000 * .5 * float(chi2.ppf(1-alpha, 2*(n+1)))


def union_bounds(area_1, area_2, common_upper):
    possible_intersection = min(area_1, area_2, common_upper)
    return area_1+area_2-possible_intersection, area_1+area_2


def evidence():
    raw = {key: (BASE/name).read_bytes() for key,name in INPUTS.items()}
    hashes = {key:dig(value) for key,value in raw.items()}
    j = {key:json.loads(value) for key,value in raw.items()}
    a_lock, a_wave, a_ais = (j[f"april_{k}"] for k in ("lock","wave","ais"))
    assert not a_lock["echo_or_ais_used_before_plan"]
    assert a_wave["prelock_sha256"]==hashes["april_lock"] and a_ais["blind_sha256"]==hashes["april_wave"]
    april_area = a_wave["union_native_scored_km2"]
    assert april_area==a_lock["union_km2"]==a_wave["union_native_scored_cells"]*.0625
    april_out = a_ais["union"]["fixed_range_gate"]
    april_union = j["april_geometry_union"]
    assert april_union["current_prelock_sha256"]==hashes["april_lock"] and april_union["operations_only_on_geometry"]
    assert april_union["added_two_group_water_cells"]+april_union["overlapping_previous_group_water_cells"]==a_wave["union_native_scored_cells"]
    assert april_union["combined_unique_water_cells"]*.0625==april_union["combined_unique_water_km2"]
    a, b, c = (j[f"g1_{k}"] for k in ("lock","wave","ais"))
    assert a["pre_wave_pre_reference"] and b["before_AIS"]
    assert b["prelock_sha256"] == hashes["g1_lock"]
    assert c["wave_and_alarm_lock_sha256"] == hashes["g1_wave"]
    area_a = b["final_conditional_water_km2"]
    assert area_a == a["chosen_water_cells"] * .0625
    d, e, f = (j[f"g4_{k}"] for k in ("lock","wave","ais"))
    assert d["no_echo_or_AIS_yet"] and e["read_before_official_ship_reference"]
    assert e["plan_sha256"] == hashes["g4_lock"] and f["blind_sha256"] == hashes["g4_wave"]
    area_b = e["area_with_complete_wave_support_km2"]
    assert area_b == d["expected_union_km2"] == e["cells_with_complete_wave_support"]*.0625
    g, h, i = (j[f"poland_{k}"] for k in ("lock", "wave", "ref"))
    assert g["blind_before_compared_reference"] and not h["reference_timeseries_read_before_alarms"]
    assert h["prelock_sha256"] == hashes["poland_lock"] and i["blind_receipt_sha256"] == hashes["poland_wave"]
    assert h["external_coverage_conditionally_calibrated_only"]
    assert h["groups"]["31"]["pilot_region_control"]["candidate_hash_equal"]
    area_p = h["scored_nonoverlapping_area_km2"]
    assert area_p == h["scored_cell_count"] * .25
    assert not c["full_vessel_inventory_available"] and not f["complete_ship_truth_available"]
    assert i["complete_concurrent_independent_ship_inventory"] is None
    geometry = j["shared_44a7_geometry"]
    full = [geometry["groups"][str(k)]["water_cells"]*.0625 for k in (1,4)]
    combined = geometry["all_groups_union_km2"]
    common_upper = sum(full)-combined
    lower, upper = union_bounds(area_a,area_b,common_upper)
    measured = j["exact_44a7_scanned_union"]
    assert measured["immutable_plan_receipts_sha256"] == {"1":hashes["g1_lock"], "4":hashes["g4_lock"]}
    assert measured["individual_frozen_geometry_hashes_exact"] and not measured["read_echo_or_reference"]
    assert measured["surveyed_union_km2"]==measured["union_count"]*.0625
    assert measured["overlapping_km2"]==measured["overlapping_count"]*.0625
    assert lower<=measured["surveyed_union_km2"]<=upper
    assert area_a+area_b-measured["overlapping_km2"]==measured["surveyed_union_km2"]
    alarms_a = b["with_8dB_matched_range_gate"]["final_blind_alerts"]
    alarms_b = e["joint_gate_counts"]["final_blind_alerts"]
    alarms_p = [sum(value["ten_db_alarms"][k] for value in h["groups"].values()) for k in range(2)]
    denmark_a = c["blind_detector_associations"]["matched_gate"]["all_reference_matches"]
    denmark_b = {radius: x["matched_gate_pairs"] for radius,x in
                 f["interpreted_reference_scope"]["union"]["all"]["radii"].items()}
    return dict(source_sha256=hashes, evaluation_qualification={
        "formally_admitted_exposure_km2":0,
        "april_new_groups":dict(actual_conditional_km2=april_area, alarms=april_out["alerts"],
            known_AIS_matches=april_out["matched_all"], sparse_AIS_references=april_out["eligible_keys"],
            sparse_AIS_moving_references=april_out["eligible_moving"], independently_acquired_relative_to_44A7=True,
            part_of_prior_development_mother_acquisition=True,
            all_five_april_scanned_groups_exact_union_km2=april_union["combined_unique_water_km2"],
            new_unique_area_relative_to_prior_april_scanned_groups_km2=april_union["added_two_group_water_cells"]*.0625),
        "g1":dict(actual_conditional_km2=area_a, alarms=alarms_a, known_AIS_matches=denmark_a,
                  sparse_AIS_references=c["sparse_reference_source"]["total_distinct_civil_references"]),
        "g4":dict(actual_conditional_km2=area_b, alarms=alarms_b, known_AIS_matches=denmark_b,
                  sparse_AIS_references=f["official_source_and_union_census"]["total_distinct_civil_references"]),
        "denmark_same_mother_conditional_area_lower_upper_km2":[lower,upper],
        "denmark_intersection_upper_km2":common_upper,
        "denmark_exact_same_mother_conditional_union_km2":measured["surveyed_union_km2"],
        "denmark_exact_same_mother_conditional_overlap_km2":measured["overlapping_km2"],
        "poland":dict(actual_conditional_km2=area_p,
                      prior_pilot_inside_not_added_km2=j["poland_old_area"]["cell_area_km2"],
                      alarms_by_tx_clock=alarms_p,
                      dated_facility_proximity_500m_by_tx_clock=i["groups"]["31"]["fixed_near_alarm_by_tx"]["500"]),
        "formal_engineering_metrics":None, "two_mother_products_use_compatible_detectors":False},
        statistical_counterfactual={
            "assumption":"Homogeneous Poisson, one common locked detector, fully verified truth and exposure",
            "one_sided_confidence":.95, "required_km2_by_false_alarm_count":{k:exposure_required(k) for k in range(4)},
            "if_poland_alone_were_qualified":dict(area_km2=area_p,
                  upper_per_1000_km2_by_hypothetical_false_count={
                      k:exposure_required(k)/area_p for k in range(4)},
                  maximum_fp_for_point_budget=int(area_p//1000),
                  maximum_fp_for_confidence_upper_budget=max(k for k in range(4) if exposure_required(k)<=area_p))})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    target = HERE/"summary.json"
    body = (json.dumps(evidence(), indent=2, sort_keys=True)+"\n").encode()
    if args.verify:
        assert body == target.read_bytes()
        (HERE/"verification.json").write_text(
            json.dumps(dict(byte_exact=True, sha256=dig(body)), indent=2)+"\n", encoding="utf8")
    else:
        with target.open("xb") as stream:
            stream.write(body)


if __name__ == "__main__":
    main()
