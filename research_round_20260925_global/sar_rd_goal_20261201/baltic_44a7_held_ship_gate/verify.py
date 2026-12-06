"""Audit the fixed Baltic candidate branches and sparse reference links offline."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PAST=HERE.parent/"baltic_44a7_group1_blind_water"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(x):
    body=json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    return sha256(body).hexdigest()


def check():
    old=read(PAST/"blind.json")
    lock,blind,result=(read(HERE/name) for name in ("lock.json","blind.json","results.json"))
    assert lock["original_blind_fingerprint"]==digest(old)
    assert blind["lock_fingerprint"]==digest(lock)
    assert result["blind_fingerprint"]==digest(blind)
    assert lock["half_indices"]==[[0,32],[32,64]]
    assert lock["planned_compressed_echo_bytes"]==old["compressed_echo_bytes"]==12739716
    assert lock["planned_objects"]==len(old["measured_Wave_objects"])==39
    assert lock["locked_before_ordinary_waveform_or_AIS_read"] and blind["original_exact_alarm_and_echo_replay"]
    assert blind["fixed_water_km2"]==old["final_conditional_water_km2"]==206.875
    counts=blind["branch_counts"]
    assert counts["published_gate"]==29
    assert counts["held_both_range_and_frequency"]<=counts["held_both_range"]<=counts["held_either_range"]<=29
    assert counts["held_both_range_and_frequency"]<=counts["held_both_frequency"]<=29
    assert result["independent_strict_references"]==5 and result["moving_reference_count"]==4
    assert all(result[x] is None for x in ("precision","recall","false_alarm_density"))
    assert blind["max_half_parseval_relative_error"]<1e-12
    for radius,r in ((120,0),(200,2),(240,4)):
        cohort=result["radii_result"][str(radius)]
        assert cohort["all"]["published_gate"]["matches"]==r
        for seq in cohort.values():
            for k,x in seq.items():
                assert x["matches"]<=counts[k]
                assert x["matches"]==x["same_identity"]+x["newly_associated_references"]
                assert x["same_complete_alarm"]<=x["same_identity"]
                assert seq["published_gate"]["matches"]==x["same_identity"]+x["prior_ship_matches_lost"]
    return dict(verified=True, branch_counts=counts, fixed_240_m=result["radii_result"]["240"],
                lock_sha256=digest(lock),result_sha256=digest(result))


if __name__=="__main__":
    print(json.dumps(check(),indent=2,sort_keys=True))

