"""Check the preregistered public transport and anonymous pairing evidence."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"baltic_44a7_group1_blind_water"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(name,base=HERE):
    return json.loads((base/name).read_bytes())


def verify():
    p,r,a = (read(name) for name in ("prelock.json","blind_replay.json","pairing.json"))
    originally = read("blind.json",PRIOR)
    assert p["pre_echo_and_pre_ais"] and r["AIS_not_open_yet"] and not a["formal_confirmation_scored"]
    assert p["source_sha256"]==sha(HERE/"study.py")
    assert p["protocol_sha256"]==sha(HERE/"PROTOCOL_ZH.md")
    assert p["prior_geometry_lock_sha256"]==sha(PRIOR/"prelock.json")
    assert p["prior_blind_lock_sha256"]==sha(PRIOR/"blind.json")
    assert p["prior_reference_lock_sha256"]==sha(PRIOR/"ais.json")
    assert p["unchanged_detector_source_sha256"]==sha(PRIOR/"study.py")
    assert r["pre_echo_pre_ais_lock_sha256"]==sha(HERE/"prelock.json")
    assert a["blind_replay_sha256"]==sha(HERE/"blind_replay.json")
    assert r["exact_primary_alert_rows_reproduced"] and r["exact_prior_all_waveforms_reproduced"]
    assert r["exact_prior_per_window_validation_reproduced"]
    assert r["original_and_gate_alarm_digest"]==originally["blind_alarm_sha256"]
    assert r["all_compressed_echo_bytes"]==p["compressed_echo_byte_bound"]==12_739_716
    assert r["original_echo_object_count"]==39 and r["fixed_coverage_km2"]==206.875
    assert r["all_branch_alarms"]["original"]["final_blind_alerts"]==37
    assert r["all_branch_alarms"]["matched_gate"]["final_blind_alerts"]==29
    assert a["unique_strict_reference_count"]==5 and a["moving_reference_count"]==4
    assert not a["underlying_track_identity_or_alarm_coordinate_saved"]
    for group,n in (("same_window_all",5),("same_window_moving",4)):
        for radius,pressure in a[group].items():
            for method,v in pressure["comparisons"].items():
                assert v["baseline_only"]+v["other_only"]+v["same_reference_intersection"]+v["not_associated_by_either"]==n
                assert v["baseline_pair_reference_count"]==v["baseline_only"]+v["same_reference_intersection"]
                assert v["other_pair_reference_count"]==v["other_only"]+v["same_reference_intersection"]
                assert 0<=v["shared_same_complete_alarm"]<=v["shared_same_native_peak"]<=v["same_reference_intersection"]
                assert v["other_pair_reference_count"]<=r["all_branch_alarms"][method]["final_blind_alerts"]
            for values in pressure["branch_association_grid_distance_m_quartiles"].values():
                assert values is None or 0<=values[0]<=values[-1]<=float(radius)
    print(json.dumps({n:{"bytes":(HERE/n).stat().st_size,"sha256":sha(HERE/n)} for n in (
        "PROTOCOL_ZH.md","study.py","replay.py","prelock.json","blind_replay.json","pairing.json","RESULT_ZH.md","verify.py")},sort_keys=True))


if __name__=="__main__":
    verify()
