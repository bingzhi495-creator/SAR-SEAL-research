"""Validate no-coordinate Group 4 blind archive and strict association receipts."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE/name).read_bytes())


def verify():
    p,b,a = [read(q) for q in ("prelock.json","blind.json","ais.json")]
    assert p["no_echo_or_AIS_yet"] and b["read_before_official_ship_reference"]
    assert b["full_alarm_geometry_not_saved"] and a["no_identities_or_locations_saved"]
    assert not a["formal_independent_confirmation_scored"] and not a["complete_ship_truth_available"]
    assert p["group"]==b["group"]==4 and p["geometry_group_water_cells"]==12160
    assert p["source_sha256"]==sha(HERE/"study.py")
    assert p["protocol_sha256"]==sha(HERE/"PROTOCOL_ZH.md")
    assert p["previous_geometry_sha256"]==sha(PUBLIC/"baltic_44a7_iw3_groups1_4_reference"/"geometry_lock.json")
    assert p["unchanged_group1_scan_source_sha256"]==sha(PUBLIC/"baltic_44a7_group1_blind_water"/"study.py")
    assert p["unchanged_OS_CFAR_source_sha256"]==sha(PUBLIC/"norway_06685c_blind_OS_CFAR"/"detect.py")
    assert b["plan_sha256"]==sha(HERE/"prelock.json")
    assert a["blind_sha256"]==sha(HERE/"blind.json")
    seen = set()
    all_water = 0.
    total_bytes = 0
    for stripe,plan in p["registered_stripes"].items():
        m = b["stripe_measurement"][stripe]
        shapes = {(y,x) for y,x,_,_ in m["objects"]}
        assert not seen & shapes
        seen |= shapes
        assert [o[:3] for o in m["objects"]]==plan["object_bytes"]
        assert len(m["objects"])<=42
        assert m["actual_wave_bytes"]==sum(o[2] for o in m["objects"])==plan["compressed_echo_bound"]<=16 << 20
        assert m["actual_water_cells"]==plan["cells"]==sum(v["confirmed_cells"] for v in m["windows"].values())
        all_water += m["actual_water_km2"]
        total_bytes += m["actual_wave_bytes"]
    assert total_bytes==b["total_compressed_echo_bytes"]
    assert all_water==b["area_with_complete_wave_support_km2"]==p["expected_union_km2"]
    for scope, cohorts in a["interpreted_reference_scope"].items():
        current = (b["joint_original_counts"],b["joint_gate_counts"]) if scope=="union" else (
            b["stripe_measurement"][scope]["original"],b["stripe_measurement"][scope]["matched_gate"])
        for cohort,entry in cohorts.items():
            n=entry["eligible_civil_refs"]
            for radius,x in entry["radii"].items():
                assert x["original_pairs"]==x["same_reference_keys"]+x["only_original"]<=n
                assert x["matched_gate_pairs"]==x["same_reference_keys"]+x["only_matched_gate"]<=n
                assert x["same_complete_alarm"]<=x["same_reference_keys"]
                assert current[0]["final_blind_alerts"]==x["original_pairs"]+x["unmatched_original_alarms"]
                assert current[1]["final_blind_alerts"]==x["matched_gate_pairs"]+x["unmatched_matched_gate_alarms"]
    print(json.dumps({n:{"bytes":(HERE/n).stat().st_size,"sha256":sha(HERE/n)} for n in (
        "PROTOCOL_ZH.md","RESULT_ZH.md","study.py","prelock.json","blind.json","ais.json","verify.py")},sort_keys=True))


if __name__=="__main__":
    verify()
