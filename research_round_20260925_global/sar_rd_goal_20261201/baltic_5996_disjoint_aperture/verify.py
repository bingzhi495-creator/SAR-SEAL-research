"""Verify the full/split public radar study's anonymous receipt chain."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baltic_5996_two_group_blind"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    lock, blind, ref = (read(HERE/n) for n in ("lock.json", "alerts.json", "reference.json"))
    original = read(BASE/"blind_receipt.json")
    assert lock["protocol_sha256"] == sha(HERE/"PROTOCOL_ZH.md")
    assert lock["source_sha256"] == sha(HERE/"study.py")
    assert lock["inherited_full_lock_sha256"] == sha(BASE/"prelock.json")
    assert blind["lock_sha256"] == sha(HERE/"lock.json")
    assert blind["inherited_full_alerts"] == sha(BASE/"blind_receipt.json")
    assert ref["alerts_sha256"] == sha(HERE/"alerts.json")
    assert lock["pulse_boundary"] == [0,32,64]
    assert lock["threshold_db"]==10 and lock["followup_reference_not_read"]
    assert not blind["candidate_coordinates_saved"] and not blind["formal_confirmation_scored"]
    assert ref["formal_engineering_metrics"] is None
    groups = blind["groups"]
    assert set(groups) == {"25","31"} and set(lock["aliases"]) == set(ref["disjoint"])
    for group,v in groups.items():
        assert v["original_candidate_digest_exact"]
        assert v["object_count"] == original["groups"][group]["received_objects"] == 128
        assert v["bytes_received"] == original["groups"][group]["actual_raw_wave_bytes"]
        assert v["inherited_ten_db_alarms"] == original["groups"][group]["ten_db_alarms"]
        assert v["independent_direct_sum_checks"] == 12 and v["max_relative_direct_delta"] < 1e-14
        assert set(v["arms"]) == set(lock["aliases"])
        for key, item in v["arms"].items():
            for clock,row in enumerate(item["by_clock"]):
                assert row["original_alarms_exact"]<=row["original_alarms_paired_500m"]<=row["ten_db_alarms"]
                assert row["equal_original_alarm_count"]==v["inherited_ten_db_alarms"][clock]
                assert row["equal_count_paired_500m"]<=row["equal_original_alarm_count"]
                assert ref["disjoint"][key][group]["fixed_near_alarm_by_tx"]["500"][clock]<=row["ten_db_alarms"]
    assert sum(v["bytes_received"] for v in groups.values()) == lock["raw_cap_bytes"]
    assert sum(v["area_km2"] for v in groups.values())==original["scored_nonoverlapping_area_km2"]
    result = dict(source_chain_verified=True, data_objects_verified=256, formal_confirmation_scored=False,
                  actual_readout_reproduces_original_candidate_digests=True,
                  sha256={n:sha(HERE/n) for n in ("lock.json","alerts.json","reference.json")})
    (HERE/"verification.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
