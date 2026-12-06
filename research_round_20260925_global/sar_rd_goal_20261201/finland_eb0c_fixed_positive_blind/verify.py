"""Independently check the public Finnish plan, actual support and sparse scoring."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def get(name):
    return json.loads((HERE/name).read_bytes())


def check():
    plan = get("prelock.json")
    assert plan["source_sha256"] == file_digest(HERE/"study.py")
    assert plan["protocol_sha256"] == file_digest(HERE/"PROTOCOL_ZH.md")
    assert plan["fixed_detector_sha256"] == file_digest(HERE.parent/"denmark_0674b9_groups21_24_blind_rd"/"study.py")
    assert plan["positive_group_prior_sha256"] == file_digest(HERE.parent/"independent_public_coastal_pairs"/"partial_civilian_rd.json")
    assert plan["earlier_group0_azimuth_chunk"] == 41 and plan["earlier_group0_archive_shape"] == [656,23726]
    assert not plan["new_waveform_or_individual_AIS_before_plan"]
    assert plan["prior_public_AIS_summary_used_only_to_select_source_bursts"]
    assert set(plan["actual_groups"]) == {"1","4"}
    assert plan["planned_echo_bytes"] == sum(p["planned_echo_bytes"] for p in plan["actual_groups"].values())
    assert 0 < plan["planned_echo_bytes"] <= plan["echo_cap_bytes"] == 48 << 20
    assert plan["union_supported_km2"] == plan["union_supported_cells"] * .0625
    p = plan["production"]
    assert p["source_GRD"].endswith("_4E82") and p["source_lineage_L0"].endswith("_EB0C.SAFE")
    assert not p["source_ship_references_loaded"]
    assert p["cal_archive"]["bytes"] == 625139 and p["steering_IW2_deg_per_s"] == .979863325
    for group in plan["actual_groups"].values():
        assert group["geometry_cells"] >= group["supported_cells"] > 0
        assert group["planned_raw_objects"] == sum(v["objects"] for v in group["per_window"].values())
        assert group["supported_cells"] == sum(v["scanned_cells"] for v in group["per_window"].values())
        assert len(group["per_window"]) == group["windows"] <= 16
    if not (HERE/"blind.json").is_file():
        print("Admitted plan checks passed")
        return
    observed = get("blind.json")
    assert observed["echo_read_before_reference"] and not observed["individual_alarms_saved"]
    assert observed["prelock_sha256"] == file_digest(HERE/"prelock.json")
    assert observed["actual_search_km2"] == plan["union_supported_km2"]
    arms = {"original":"pre_dedup_candidates","fixed_range_gate":"pre_dedup_gate_candidates"}
    for name, v in observed["per_group"].items():
        group = plan["actual_groups"][name]
        assert v["actual_compressed_echo_bytes"] == group["planned_echo_bytes"]
        assert v["measured_cells"] == group["supported_cells"]
        assert v["raw_objects"] == group["planned_raw_objects"]
        assert set(v["per_window"]) == set(group["per_window"])
        for start,w in v["per_window"].items():
            assert w["objects"] == group["per_window"][start]["objects"]
            assert w["number_full_native_range_cells"] == group["per_window"][start]["scanned_cells"]
            assert w["score_exact_under_measured_slice"]
            assert 0 <= w["prior_distance_check"] <= 1e-10 and 0 <= w["prior_fft_energy_check"] <= 1e-12
    for arm, col in arms.items():
        total = observed["merged"][arm]
        pre = sum(w[col] for scope in observed["per_group"].values() for w in scope["per_window"].values())
        assert total["before_native_dedup"] == pre
        assert pre == total["final_blind_alerts"] + total["spatially_suppressed"] + total["identical_native_peak_suppressed"]
    if not (HERE/"ais.json").is_file():
        print("Admitted plan and blind waveform checks passed")
        return
    official = get("ais.json")
    assert official["blind_sha256"] == file_digest(HERE/"blind.json")
    assert not official["authoritative_complete_vessel_truth"] and not official["formal_work_point_scored"] and not official["references_saved"]
    assert official["source"]["license"] == "CC-BY-4.0"
    assert all(member["crc32_verified"] for member in official["source"]["selected_members"].values())
    for clock in ("receiver","reported_second"):
        short, long = (official["cohorts"][f"{clock}_{w}"] for w in (15,30))
        assert 0 <= short["strict_unique"] <= long["strict_unique"]
    for c in official["cohorts"].values():
        assert 0 <= c["moving_1kn"] <= c["strict_unique"]
        assert max(c["per_group_contacts"].values()) <= c["strict_unique"] <= sum(c["per_group_contacts"].values())
        for name, curve in c["arms"].items():
            n = observed["merged"][name]["final_blind_alerts"]
            past = (0,0)
            for r in ("120","200","240"):
                w = curve[r]
                assert past[0] <= w["all_matches"] <= min(c["strict_unique"],n)
                assert past[1] <= w["moving_matches"] <= min(c["moving_1kn"],w["all_matches"])
                past = w["all_matches"],w["moving_matches"]
    print(json.dumps({x:file_digest(HERE/x) for x in ("prelock.json","blind.json","ais.json")},sort_keys=True))


if __name__ == "__main__":
    check()
