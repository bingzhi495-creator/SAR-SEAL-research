"""Independently verify the public two-group detector and AIS accounting."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent

def raw_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def load(name):
    path = HERE/name
    return json.loads(path.read_bytes()), raw_hash(path)


def check():
    lock, lock_sha = load("prelock.json")
    blind, blind_sha = load("blind.json")
    ais, ais_sha = load("ais.json")
    prior = json.loads((HERE.parent/"denmark_0674b9_groups21_24_new_looks"/"geometry_lock.json").read_bytes())
    assert lock["protocol"] == raw_hash(HERE/"PROTOCOL_ZH.md")
    assert lock["study"] == raw_hash(HERE/"study.py")
    for p, checksum in lock["referents"].items():
        assert checksum == raw_hash(HERE.parent/p)
    assert blind["prelock_sha256"] == lock_sha and ais["blind_sha256"] == blind_sha
    assert not lock["echo_or_ais_used_before_plan"] and blind["raw_before_ais"]
    assert blind["union_native_scored_cells"] == lock["union_cells"] <= 1645
    assert blind["union_native_scored_km2"] == lock["union_km2"] <= prior["conditional_area_union_km2"] == 102.8125
    assert not ais["full_vessel_truth"] and not ais["official_engineering_scored"]
    assert not ais["individual_ais_or_alert_locations_saved"] and blind["no_individual_alarms_or_coordinates_saved"]
    assert ais["official_AIS"]["live_directory_network_bytes"] == 133
    assert ais["official_AIS"]["sum_bytes_official_archive"] == 549963316
    refs = json.loads((HERE.parent/"denmark_0674b9_groups21_24_new_looks"/"reference_lock.json").read_bytes())
    assert all(ais["per_group"][g]["strict_refs"] <= ref["strict_refs"] for g,ref in refs["per_group"].items())
    assert ais["unique_qualified_two_groups"] <= refs["unique_qualified_two_groups"]
    for group in ("21", "24"):
        planned, actual = lock["groups"][group], blind["by_group"][group]
        assert planned["geometry_sha256"] == prior["groups"][group]["fixed_cell_window_sha256"]
        assert planned["geometry_cells"] >= planned["supported_cells"] == actual["measured_cells"]
        assert actual["condition_km2"] == actual["measured_cells"]*.0625
        assert planned["planned_public_echo_bytes"] == actual["actual_compressed_echo_bytes"] <= 32 << 20
        assert planned["planned_raw_objects"] == actual["raw_objects"]
        assert set(planned["per_window"]) == set(actual["per_window"])
        assert sum(w["number_full_native_range_cells"] for w in actual["per_window"].values()) == actual["measured_cells"]
        assert sum(w["actual_echo_bytes"] for w in actual["per_window"].values()) == actual["actual_compressed_echo_bytes"]
        assert sum(w["objects"] for w in actual["per_window"].values()) == actual["raw_objects"]
        for name in ("original", "fixed_range_gate"):
            field = "pre_dedup_candidates" if name == "original" else "pre_dedup_gate_candidates"
            s = actual["arms"][name]
            assert sum(w[field] for w in actual["per_window"].values()) == s["before_native_dedup"]
            verify_alarm(s, ais["by_group"][group][name])
        for win,row in actual["per_window"].items():
            p = planned["per_window"][win]
            assert p["cells"] == row["number_full_native_range_cells"]
            assert p["objects"] == row["objects"]
            assert row["score_exact_under_measured_slice"]
            assert row["prior_distance_check"] <= 1e-10 and row["prior_fft_energy_check"] <= 1e-12
    for name,s in blind["final"].items():
        assert sum(b["arms"][name]["before_native_dedup"] for b in blind["by_group"].values())==s["before_native_dedup"]
        verify_alarm(s, ais["union"][name])
    print(json.dumps(dict(prelock_sha256=lock_sha, blind_sha256=blind_sha, ais_sha256=ais_sha,
                          all_original_sources_and_anonymous_invariants=True), sort_keys=True))


def verify_alarm(stages, association):
    total = stages["final_blind_alerts"]
    assert stages["before_native_dedup"] == stages["identical_native_peak_suppressed"] + stages["spatially_suppressed"] + total
    assert total == association["alerts"]
    for r in ("120","200","240"):
        positive = association["matched_all"][r]
        assert 0 <= positive <= association["eligible_keys"]
        assert 0 <= association["matched_moving"][r] <= association["eligible_moving"]
        assert positive + association["unresolved_alerts"][r] == total


if __name__ == "__main__":
    check()
