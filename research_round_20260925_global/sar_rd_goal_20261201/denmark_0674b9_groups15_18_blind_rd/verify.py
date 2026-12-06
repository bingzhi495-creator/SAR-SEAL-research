"""Independently verify public input, coverage, alarm and sparse AIS receipts."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {"original": "pre_dedup_candidates", "fixed_range_gate": "pre_dedup_gate_candidates"}
RADII = ("120", "200", "240")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(name):
    path = HERE / name
    return json.loads(path.read_bytes()), digest(path)


def alarms(steps, association):
    total = steps["final_blind_alerts"]
    assert steps["before_native_dedup"] == (
        steps["identical_native_peak_suppressed"] + steps["spatially_suppressed"] + total)
    assert total == association["alerts"]
    assert 0 <= association["eligible_moving"] <= association["eligible_keys"]
    assert set(association["matched_all"]) == set(RADII)
    assert set(association["matched_moving"]) == set(RADII)
    assert set(association["unresolved_alerts"]) == set(RADII)
    last_all = last_moving = 0
    for radius in RADII:
        matched = association["matched_all"][radius]
        moving = association["matched_moving"][radius]
        assert last_all <= matched <= min(total, association["eligible_keys"])
        assert last_moving <= moving <= min(matched, association["eligible_moving"])
        assert matched + association["unresolved_alerts"][radius] == total
        last_all, last_moving = matched, moving


def verify():
    plan, plan_sha = load("prelock.json")
    blind, blind_sha = load("blind.json")
    ais, ais_sha = load("ais.json")
    spatial, spatial_sha = load("overlap.json")
    assert plan["protocol_sha256"] == digest(HERE / "PROTOCOL_ZH.md")
    assert plan["source_sha256"] == digest(HERE / "study.py")
    assert all(digest(HERE.parent/name) == sha for name,sha in plan["referents"].items())
    assert blind["prelock_sha256"] == spatial["prelock_sha256"] == plan_sha
    assert ais["blind_sha256"] == blind_sha
    assert not plan["waveform_or_ais_before_plan"] and blind["before_ais"]
    assert plan["both_groups_same_earlier_acquisition"]
    assert all(not flag for flag in (blind["individual_alert_positions_saved"],
               ais["individual_ais_or_alert_locations_saved"], ais["full_vessel_truth"],
               ais["official_engineering_scored"], spatial["previous_detector_or_truth_replayed"]))
    official = ais["official_AIS"]
    assert official["live_directory_network_bytes"] == official["official_index_only_bytes"] == 133
    assert official["sum_bytes_official_archive"] == 549963316 and official["local_complete_csv_crc_verified"]
    assert official["crc32_of_public_csv"] == "2f8e59cc"
    assert official["added_in_memory_clipped_civilian_track_count"] == ais["whole_area_broadcast_keys"]
    assert blind["union_native_scored_cells"] == plan["supported_union_cells"] == spatial["fresh_union_cells"]
    assert blind["union_native_scored_km2"] == plan["supported_union_km2"] == spatial["fresh_union_cells"] * .0625
    past, past_sha = load("../denmark_0674b9_groups21_24_blind_rd/overlap_receipt.json")
    assert spatial["previous_overlap_receipt_sha256"] == past_sha
    assert spatial["prior_cells"] == past["combined_unique_water_cells"] == 4104
    assert all(spatial["by_group_cells"][g] == v for g,v in past["by_group_cells"].items())
    assert all(spatial["pairwise_same_cell_counts"][g] == v for g,v in past["pairwise_same_cell_counts"].items())
    assert set(spatial["pairwise_same_cell_counts"]) == {
        f"{a}_{b}" for a,b in combinations(sorted(spatial["by_group_cells"], key=int),2)}
    assert spatial["fresh_union_cells"] == sum(
        spatial["by_group_cells"][g] for g in ("15", "18")) - spatial["pairwise_same_cell_counts"]["15_18"]
    assert spatial["fresh_union_cells"] == spatial["newly_supported_unique_cells"] + spatial["cross_union_overlap_cells"]
    assert spatial["combined_unique_cells"] == spatial["prior_cells"] + spatial["newly_supported_unique_cells"]
    assert spatial["new_unique_km2"] == spatial["newly_supported_unique_cells"] * .0625
    assert spatial["combined_unique_km2"] == spatial["combined_unique_cells"] * .0625
    for g in ("15", "18"):
        p, q = plan["groups"][g], blind["by_group"][g]
        assert p["geometry_windows"]["695"] == p["previous_central_cells"]
        assert p["geometry_cells"] >= p["supported_cells"] == q["measured_cells"] == spatial["by_group_cells"][g]
        assert p["planned_public_echo_bytes"] == q["actual_compressed_echo_bytes"] <= plan["cap_per_group_bytes"] == 32 << 20
        assert q["condition_km2"] == q["measured_cells"] * .0625
        assert p["planned_raw_objects"] == q["raw_objects"]
        assert set(p["per_window"]) == set(q["per_window"])
        for s,row in q["per_window"].items():
            original = p["per_window"][s]
            assert row["score_exact_under_measured_slice"]
            assert row["prior_distance_check"] <= 1e-10 and row["prior_fft_energy_check"] <= 1e-12
            assert original["cells"] == row["number_full_native_range_cells"]
            assert original["objects"] == row["objects"]
        for total, detail in (("measured_cells", "number_full_native_range_cells"),
                              ("actual_compressed_echo_bytes", "actual_echo_bytes"),("raw_objects", "objects")):
            assert q[total] == sum(w[detail] for w in q["per_window"].values())
        for name, field in ARMS.items():
            a = ais["by_group"][g][name]
            assert a["eligible_keys"] == ais["per_group"][g]["strict_refs"]
            assert a["eligible_moving"] == ais["per_group"][g]["moving_refs"]
            assert sum(row[field] for row in q["per_window"].values()) == q["arms"][name]["before_native_dedup"]
            alarms(q["arms"][name], a)
    for name in ARMS:
        a = ais["union"][name]
        assert a["eligible_keys"] == ais["unique_qualified_two_groups"]
        assert a["eligible_moving"] == ais["unique_moving_1kn_keys"]
        assert blind["final"][name]["before_native_dedup"] == sum(
            x["arms"][name]["before_native_dedup"] for x in blind["by_group"].values())
        alarms(blind["final"][name], a)
    print(json.dumps(dict(prelock_sha256=plan_sha, blind_sha256=blind_sha, ais_sha256=ais_sha,
                          overlap_sha256=spatial_sha, all_invariants_verified=True), sort_keys=True))


if __name__ == "__main__":
    verify()
