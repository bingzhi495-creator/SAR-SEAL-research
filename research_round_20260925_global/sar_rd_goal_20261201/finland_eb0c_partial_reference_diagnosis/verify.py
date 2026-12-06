"""Validate the original EB0C locks and diagnostic invariants."""
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
PART=HERE.parent/"finland_eb0c_partial_native_blind"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check():
    replay=read(HERE/"blind_replay.json")
    result=read(HERE/"diagnosis.json")
    original=read(PART/"blind.json")
    assert replay["all_exact_preserved"] and replay["reference_not_read_before_replay_receipt"]
    assert replay["original_plan_sha256"]==file_hash(PART/"prelock.json")
    assert replay["original_blind_sha256"]==file_hash(PART/"blind.json")
    assert replay["protocol_sha256"]==file_hash(HERE/"PROTOCOL_ZH.md")
    assert replay["ordered_echo_sha256"]==original["ordered_echo_sha256"]
    assert replay["actual_echo_bytes"]==original["echo_bytes"]==20_738_285
    assert replay["original_and_fixed_alarm_counts"]==dict(strict=dict(original=48,fixed_range_gate=39),
                                                            measured=dict(original=111,fixed_range_gate=76))
    assert result["blind_replay_sha256"]==file_hash(HERE/"blind_replay.json")
    assert result["formal_work_point_scored"] is False and result["posthoc_reference_evaluation"]
    assert result["has_individual_or_alarm_coordinate_output"] is False
    assert result["group0_civil_refs"]==1
    assert result["measured_cell_has_a_real_native_opportunity"] and not result["own_cell_in_strict_domain"]
    assert all(v["crc32_verified"] for v in result["baseline_ais_archive"]["selected_members"].values())
    shifted=result["fixed_center_shift_boxes"]
    legal=result["original_cell_rect_width_in_native_range"]*result["original_cell_rect_width_in_native_frequency"]
    assert set(shifted)=={"-2","-1","0","1","2"} and all(v["tests"]==legal for v in shifted.values())
    assert set(result["fixed_center_widened_boxes"])=={"1","2"}
    for k,v in result["fixed_center_widened_boxes"].items():
        assert v["tests"]==legal+2*int(k)*result["original_cell_rect_width_in_native_range"]
    prev=(0,0,0,0)
    for r in ("120","200","240"):
        v=result["signed_fixed_diagnostic_radius_support"][r]
        keys=("all_window_centres","actual_same_window_centres","strict_centres_any_window","strict_centres_same_window")
        current=tuple(v[k] for k in keys)
        assert all(x<=y for x,y in zip(prev,current,strict=True))
        assert current[1]<=current[0] and current[2]<=current[0] and current[3]<=min(current[1],current[2])
        assert v["original_after_dedup_same_window"]==v["fixed_range_gate_after_dedup_same_window"]==0
        assert 0<=v["cells_exceeding_original_OS_threshold"]<=current[1]
        assert v["cells_exceeding_original_OS_threshold"]==v["alarms_before_dedup_same_window"]
        prev=current
    illuminate=result["illumination"]
    assert illuminate["total_existing_windows"]==8
    assert illuminate["windows_passing_both_clock_beam_only"] <= min(
        illuminate["windows_passing_first_clock_beam_only"],illuminate["windows_passing_second_clock_beam_only"])
    if illuminate["inside_350m_inset_natural_earth_full_sea_cell"]:
        assert min(illuminate["selected_window_two_clock_worst_signed_beam_margins_deg"])<0
    distance=read(HERE/"distance_and_dedup.json")
    assert distance["base_diagnosis_sha256"]==file_hash(HERE/"diagnosis.json")
    assert distance["blind_replay_sha256"]==file_hash(HERE/"blind_replay.json")
    assert not distance["coordinates_or_identities_saved"] and not distance["original_blind_or_matching_rules_changed"]
    geometry=distance["ground_projection"]
    assert geometry["AIS_is_inside_own_cell_by_both_projections"]
    assert 250<geometry["own_center_distance_ellipsoid_m"]<geometry["own_cell_center_corner_max_distance_ellipsoid_m"]
    assert abs(geometry["own_center_distance_ellipsoid_m"]-geometry["own_center_distance_utm35n_m"])<.1
    assert geometry["custom_CEA_and_PROJ_grid_center_offset_ellipsoid_m"]<.001
    for r, pair in geometry["distance_from_AIS_to_nearest_centre_with_geod_under_radius"].items():
        assert pair["all_windows"]==result["signed_fixed_diagnostic_radius_support"][r]["all_window_centres"]==0
        assert pair["same_window"]==result["signed_fixed_diagnostic_radius_support"][r]["actual_same_window_centres"]==0
    for peak in distance["same_native_peak_retention"].values():
        assert peak["own_cell_alarm_exists_in_original_raw_proposals"]
        assert peak["original_peak_survives_exact_native_and_spatial_dedup"]
        assert not peak["original_peak_equals_own_cell_after_dedup"]
        assert peak["original_peak_equivalent_grid_cells_before_dedup"]==6
        assert 775<peak["nearest_same_window_retained_alarm_distance_ellipsoid_m"]<777
        assert peak["original_exact_peak_retained_distance_ellipsoid_m"][0]==peak["nearest_same_window_retained_alarm_distance_ellipsoid_m"]
    print(json.dumps({n:file_hash(HERE/n) for n in ("blind_replay.json","diagnosis.json","distance_and_dedup.json")},sort_keys=True))


if __name__=="__main__":
    check()
