"""Verify public 44A7 dual-receiver score tables and blind chain."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
RADIUS = ("120", "200", "240")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def get(name):
    p = HERE / name
    return json.loads(p.read_bytes()), digest(p)


def verify():
    protocol, protocol_sha = get("protocol_lock.json")
    plan, plan_sha = get("prelock.json")
    blind, blind_sha = get("blind_replay.json")
    score, score_sha = get("result.json")
    for field, name in (
        ("protocol_sha256","PROTOCOL_ZH.md"),
        ("source_sha256","study.py"),
        ("inherited_scheme_sha256","../baltic_44a7_group1_paired_identity/study.py"),
        ("second_archived_receipt_sha256","../baltic_44a7_group1_second_ais/receipt.json"),
        ("previous_detector_receipt_sha256","../baltic_44a7_group1_blind_water/blind.json"),
    ):
        assert protocol[field] == digest(HERE / name)
    assert not protocol["receiver_data_open_before_lock"] and not protocol["measured_echo_before_lock"]
    assert plan["dual_reference_protocol_sha256"] == protocol_sha
    assert plan["pre_echo_and_pre_ais"] and blind["AIS_not_open_yet"]
    assert blind["pre_echo_pre_ais_lock_sha256"] == plan_sha
    assert score["blind_replay_sha256"] == blind_sha
    assert blind["fixed_coverage_km2"] == 206.875
    assert blind["all_compressed_echo_bytes"] == plan["compressed_echo_byte_bound"] == 12_739_716
    assert blind["original_echo_object_count"] == plan["original_echo_object_count"] == 39
    assert blind["exact_prior_all_waveforms_reproduced"] and blind["exact_primary_alert_rows_reproduced"]
    assert blind["exact_prior_per_window_validation_reproduced"]
    previous, _ = get("../baltic_44a7_group1_second_ais/receipt.json")
    cols = score["second_ais_read_receipt"]
    for k in ("primary_object_bytes","stable_object_etag","range_bodies_total_bytes",
              "projected_columns","projection_body_keyless_sha256"):
        assert cols[k] == previous["projection"][k]
    assert cols["range_bodies_total_bytes"] == 10_741_593
    joint = score["common_same_window_cell_references"]
    assert score["official_strict_count"] == 5 and joint == score["second_strict_count"] == 1
    assert score["unshared_secondary_count"] == 0 and score["shared_same_window_offset_m"] == [0.0]
    assert all(0 < x <= 30 for xs in score["shared_roster_bracket_seconds_official_then_second"] for x in xs)
    assert (not score["authoritative_complete_vessel_truth"] and not score["formal_engineering_scored"]
            and not score["identities_positions_or_echoes_saved"])
    for name, method in score["branches"].items():
        count = method["alarms"]
        assert count == blind["all_branch_alarms"][name]["final_blind_alerts"]
        last = (0,0,0)
        for r in RADIUS:
            row = method["by_radius"][r]
            total = row["official_all_matches"]
            assigned = row["joint_reference_matches_in_official_assignment"]
            alone = row["joint_reference_matches_after_assessing_just_joint"]
            pairs = row["joint_same_window_pairs_passing_radius"]
            assert row["official_all_reference_count"] == 5
            assert last[0] <= total <= min(count,5)
            assert 0 <= assigned <= min(alone,total) and last[1] <= alone <= min(pairs,joint)
            assert last[2] <= pairs <= joint * count
            assert alone == len(row["joint_assessment_match_distances_m"])
            assert all(0 <= d <= int(r) for d in row["joint_assessment_match_distances_m"])
            last = (total,alone,pairs)
    print(json.dumps(dict(protocol_sha256=protocol_sha, prelock_sha256=plan_sha, blind_sha256=blind_sha,
                          result_sha256=score_sha, independently_verified_receipt_chain=True),sort_keys=True))


if __name__ == "__main__":
    verify()
