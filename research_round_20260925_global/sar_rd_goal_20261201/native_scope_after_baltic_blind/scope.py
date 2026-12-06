"""Combine only verified Baltic search-cell exposure and alarm/reference accounting."""
import argparse
from hashlib import sha256
import json
from math import floor, log
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
INPUTS = {
    "denmark_geometry": "baltic_44a7_group1_blind_water/prelock.json",
    "denmark_blind": "baltic_44a7_group1_blind_water/blind.json",
    "denmark_reference": "baltic_44a7_group1_blind_water/ais.json",
    "poland_geometry": "baltic_5996_group31_blind_pilot/prelock.json",
    "poland_extent": "baltic_5996_group31_blind_pilot/geometry_extent.json",
    "poland_blind": "baltic_5996_group31_blind_pilot/blind_receipt.json",
    "poland_reference": "baltic_5996_group31_blind_pilot/reference_receipt.json",
}


def summarize():
    raw = {key: (PUBLIC / name).read_bytes() for key, name in INPUTS.items()}
    hashes = {k: sha256(body).hexdigest() for k, body in raw.items()}
    j = {k: json.loads(body) for k, body in raw.items()}
    dg, db, dr = (j[f"denmark_{k}"] for k in ("geometry", "blind", "reference"))
    pg, pb, pr = (j[f"poland_{k}"] for k in ("geometry", "blind", "reference"))
    pe = j["poland_extent"]
    assert dg["pre_wave_pre_reference"] and db["before_AIS"]
    assert db["prelock_sha256"] == hashes["denmark_geometry"]
    assert dr["wave_and_alarm_lock_sha256"] == hashes["denmark_blind"]
    assert pr["blind_receipt_sha256"] == hashes["poland_blind"]
    assert pe["prelock_sha256"] == hashes["poland_geometry"]
    assert not pg["reference_loaded"] and not pb["aggregate"]["reference_loaded"]
    assert dg["chosen_water_cells"] == db["final_searched_cells"]
    assert pg["cells_eligible_for_local_score"] == pe["scoreable_cells"]
    da = db["final_conditional_water_km2"]
    pa = pe["cell_area_km2"]
    assert da == dg["chosen_water_cells"] * .25**2
    assert pa == pg["area_km2"] == pe["scoreable_cells"] * .5**2
    gd = dr["blind_detector_associations"]["matched_gate"]
    counted = [gd["unresolved_alarms"][str(t)] + gd["all_reference_matches"][str(t)] for t in (120, 200, 240)]
    assert len(set(counted)) == 1
    all_references = dr["sparse_reference_source"]["total_distinct_civil_references"]
    assert not dr["full_vessel_inventory_available"] and pr["matched_complete_ship_truth"] is None
    assert pb["aggregate"]["alerts_after_1km_nms"] == [3, 3]
    regional = {
        "44A7": dict(actual_conditional_km2=da, alarms=counted[0], ais_references=all_references,
                     ais_matches=gd["all_reference_matches"],
                     unassociated_with_matched_ais=gd["unresolved_alarms"], true_area_exposure_certified=False),
        "5996": dict(actual_conditional_km2=pa, alarms=3, dated_reference_facilities=2,
                     alarms_near_dated_facility_500m=pr["0"]["threshold_10db"]["500"],
                     facility_near_alarm_identity_proven=False, true_area_exposure_certified=False),
    }
    observed_conditionally = sum(v["actual_conditional_km2"] for v in regional.values())
    required = -1000 * log(.05)
    return dict(source_sha256=hashes, by_pass=regional,
        conditional_total_km2=observed_conditionally, actual_formal_exposure_admitted_km2=0,
        if_all_coverage_were_eligible_pooled_most_optimistic_zero_fp_upper_per_1000_km2=required/observed_conditionally,
        if_all_coverage_were_eligible_pooled_integer_fp_point_budget=floor(observed_conditionally/1000),
        zero_fp_conditional_exposure_required_km2=required,
        if_all_coverage_were_eligible_remaining_exposure_km2=required-observed_conditionally,
        both_passes_full_reference_available=False, detectors_compatible_for_actual_pooled_metric=False,
        precision_recall_and_fp_density_formal=None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    target = HERE / "summary.json"
    text = (json.dumps(summarize(), sort_keys=True, indent=2) + "\n").encode()
    if args.verify:
        assert text == target.read_bytes()
        (HERE / "verification.json").write_bytes((json.dumps(
            {"byte_exact": True, "sha256": sha256(text).hexdigest()}, indent=2) + "\n").encode())
    else:
        with target.open("xb") as fp:
            fp.write(text)


if __name__ == "__main__":
    main()
