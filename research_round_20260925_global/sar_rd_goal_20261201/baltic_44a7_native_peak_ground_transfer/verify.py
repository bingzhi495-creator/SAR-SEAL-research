"""Verify source provenance, fixed counts, and one-to-one matched distances."""
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
BASE=HERE.parent
FIN=BASE/"finland_native_peak_ground_inversion"
OLD=BASE/"baltic_44a7_group1_blind_water"
PAIR=BASE/"baltic_44a7_group1_paired_identity"
DUAL=BASE/"baltic_44a7_dual_ais_fixed_score"
RADI=("120","200","240")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def verify():
    a,b,c,d,e=(read(HERE/f"{x}.json") for x in (
        "protocol_lock","wave_prelock","blind_replay","location_lock","result"))
    for k,p in (("source_sha256",HERE/"study.py"),("protocol_sha256",HERE/"PROTOCOL_ZH.md"),
                ("model_geometry_sha256",FIN/"study.py"),("model_geometry_protocol_sha256",FIN/"PROTOCOL_ZH.md"),
                ("original_detector_sha256",OLD/"study.py"),("original_blind_sha256",OLD/"blind.json"),
                ("original_domain_sha256",OLD/"prelock.json"),("original_pair_identity_sha256",PAIR/"blind_replay.json")):
        assert a[k]==digest(p)
    assert a["primary_hypothesis"]==e["primary_location_hypothesis"]=="original_clock/0.0"
    assert a["controlled_velocities_m_s"]==[-2.,0.,2.]
    assert not a["gate_or_primary_alarm_selection_changed"] and not a["guessed_aperture_or_truth_before_lock"]
    assert b["top_protocol_sha256"]==d["protocol_lock_sha256"]==digest(HERE/"protocol_lock.json")
    assert b["pre_echo_and_pre_ais"] and c["AIS_not_open_yet"] and d["all_locations_frozen_before_AIS"]
    assert c["pre_echo_pre_ais_lock_sha256"]==digest(HERE/"wave_prelock.json")
    assert c["exact_prior_all_waveforms_reproduced"] and c["exact_primary_alert_rows_reproduced"]
    assert d["blind_replay_sha256"]==digest(HERE/"blind_replay.json")
    assert d["no_resuppression_no_new_candidates"]
    assert c["original_echo_object_count"]==39 and c["all_compressed_echo_bytes"]==12739716
    assert c["fixed_coverage_km2"]==d["chosen_fixed_support_km2"]==206.875
    assert abs(d["source_sampling_frequency_hz"]-4*37.53472224e6*5/16)<.001
    assert e["localization_lock_sha256"]==digest(HERE/"location_lock.json")
    assert e["official_strict_vessels"]==5 and e["official_moving_1kn"]==4
    assert e["dual_strict_vessels"]==1 and e["dual_common_source_offset_m"]==[0.0]
    assert not e["peak_object_identity_verified"] and not e["formal_confirmation"] and not e["saved_alarm_or_contact_coordinates"]
    dual=read(DUAL/"result.json")["branches"]
    original=read(OLD/"ais.json")["blind_detector_associations"]
    for name,n in (("original",37),("matched_gate",29)):
        loc=d["arms"][name]
        score=e["arms"][name]
        assert loc["original_threshold_and_alert_count"]==score["unchanged_alert_count"]==n
        assert n==c["all_branch_alarms"][name]["final_blind_alerts"]
        assert sum(loc["same_window_raw_cell_proposals_per_original_peak"].values())==n
        assert d["source_proposal_count"][name]==c["all_branch_alarms"][name]["before_native_dedup"]
        assert set(loc["states"])==set(score["by_ground_rule"])
        assert len(loc["states"])==8 and len({v["peak_order_position_digest"] for v in loc["states"].values()})>=3
        assert loc["states"]["old_representative"]["old_to_representative_distance_m_min_median_max"]==[0.,0.,0.]
        for r,q in score["original_reported_UTM_baseline"]["by_radius"].items():
            assert q["total_matches"]==original[name]["all_reference_matches"][r]
            assert q["shared_matches_in_dual_only_assignment"]==dual[name]["by_radius"][r]["joint_reference_matches_after_assessing_just_joint"]
            assert all(abs(x-y)<1e-4 for x,y in zip(q["dual_only_assigned_distances_m"],
                       dual[name]["by_radius"][r]["joint_assessment_match_distances_m"],strict=True))
        for branch,scope in score["by_ground_rule"].items():
            previous=(0,0,0)
            for r in RADI:
                x=scope["by_radius"][r]
                counts=(x["total_matches"],x["moving_only_matches"],x["shared_matches_in_dual_only_assignment"])
                assert all(k<=v for k,v in zip(previous,counts,strict=True))
                assert counts[0]<=5 and counts[1]<=min(counts[0],4) and counts[2]<=1
                assert x["shared_matches_in_all_assignment"]<=min(counts[0],counts[2])
                assert len(x["all_assignment_distances_m"])==counts[0]
                assert len(x["dual_only_assigned_distances_m"])==counts[2]
                assert all(0<=v<=int(r) for v in x["all_assignment_distances_m"]+x["dual_only_assigned_distances_m"])
                assert x["common_reference_and_same_original_peak"]<=x["common_reference_with_original"]<=counts[0]
                previous=counts
    print(json.dumps({f:digest(HERE/f) for f in ("protocol_lock.json","blind_replay.json","location_lock.json","result.json")},
                     sort_keys=True))


if __name__=="__main__":
    verify()
