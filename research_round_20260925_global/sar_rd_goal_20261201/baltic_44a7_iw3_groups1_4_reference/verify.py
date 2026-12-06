"""Validate the scoped chronological receipt chain without opening radar or track archives."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def sha(name):
    return sha256((HERE / name).read_bytes()).hexdigest()


def main():
    geometry = read("geometry_lock.json")
    reference = read("reference_lock.json")
    replay = read("geometry_replay.json")
    assert replay["same_retained_geometry_and_AIS_free_grid"]
    assert replay["clock_restored_after_unrelated_legacy_import"]
    assert replay["original_geometry_lock_sha256"] == sha("geometry_lock.json")
    result = read("measurement.json")
    assert geometry["locked_before_AIS_and_echo"] and reference["reference_plan_pre_wave"]
    assert geometry["preread_protocol_sha256"] == sha("PROTOCOL_ZH.md")
    assert geometry["source_sha256"] == sha("study.py")
    assert reference["geometry_lock_sha256"] == sha("geometry_lock.json")
    assert result["reference_lock_sha256"] == sha("reference_lock.json")
    assert not reference["formal_confirmation_scored"]
    assert not result["full_ship_population_scored"] and not result["identities_saved"]
    assert geometry["all_groups_union_km2"] == 1436.75
    assert [geometry["groups"][g]["water_cells"] for g in ("1","4")] == [12116,12160]
    history = reference["history"]
    assert [history["stats"][g]["locked_wet_grid_reference_count"] for g in ("1","4")] == [5,2]
    assert [history["stats"][g]["moving_1_kn_keys"] for g in ("1","4")] == [4,2]
    assert reference["planned_wave_bytes"] == sum(v["planned_wave_bytes"] for v in reference["exact_wave_plans"].values())
    assert 0 < result["actual_wave_bytes"] == reference["planned_wave_bytes"] <= 8 << 20
    assert 0 < reference["planned_wave_object_count"] <= 24
    for g, group in result["groups"].items():
        plan = reference["exact_wave_plans"][g]
        assert group["compressed_waveform_bytes"] == plan["planned_wave_bytes"]
        assert len(set(group["wave_sha256"])) == plan["planned_wave_objects"]
        assert all(len(h) == 64 and int(h, 16) > 0 for h in group["wave_sha256"])
        for profile in group["profiles"].values():
            assert 0 <= profile["joint_pass"] <= profile["valid"] == plan["sample_control_valid_population"]
            assert sorted(profile["contrast_dB_min_median_max"]) == profile["contrast_dB_min_median_max"]
    print(json.dumps({n:{"bytes":(HERE/n).stat().st_size,"sha256":sha(n)} for n in (
        "PROTOCOL_ZH.md","study.py","replay.py","geometry_lock.json","geometry_replay.json","reference_lock.json",
        "measurement.json","RESULT_ZH.md","verify.py")},sort_keys=True))


if __name__ == "__main__":
    main()
