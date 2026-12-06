"""Verify the chronological public-data blind detection and official archive receipts."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_bytes())


def sha(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def verify():
    pre = load("prelock.json")
    blind = load("blind.json")
    ais = load("ais.json")
    assert pre["pre_wave_pre_reference"] and blind["before_AIS"] and not ais["formal_confirmation_scored"]
    assert pre["protocol_sha256"] == sha("PROTOCOL_ZH.md")
    assert pre["source_sha256"] == sha("study.py")
    assert blind["prelock_sha256"] == sha("prelock.json")
    assert ais["wave_and_alarm_lock_sha256"] == sha("blind.json")
    assert pre["previous_full_geometry_sha256"] == sha("../baltic_44a7_iw3_groups1_4_reference/geometry_lock.json")
    assert pre["ranking_source_sha256"] == sha("../norway_06685c_blind_OS_CFAR/detect.py")
    assert blind["final_searched_cells"] == pre["chosen_water_cells"]
    assert blind["final_conditional_water_km2"] == .0625*pre["chosen_water_cells"]
    assert blind["contiguous_largest_water_km2"] == .0625*pre["largest_connected_cells"]
    assert sum(v["confirmed_cells"] for v in blind["stats_per_window"].values()) == pre["chosen_water_cells"]
    rows = blind["measured_Wave_objects"]
    assert 0 < len(rows) <= 42 and pre["exact_objects"] == [v[:3] for v in rows]
    assert 0 < sum(v[2] for v in rows) == pre["total_planned_bytes"] == blind["compressed_echo_bytes"] <= 16 << 20
    assert len({v[3] for v in rows}) == len(rows) and not blind["alarm_positions_saved"]
    groups = ("baseline_original","with_8dB_matched_range_gate")
    for baseline, branch in zip(("original","matched_gate"),groups,strict=True):
        disposition = ais["blind_detector_associations"][baseline]
        n = blind[branch]["final_blind_alerts"]
        assert all(x + disposition["unresolved_alarms"][key] == n
                   for key,x in disposition["all_reference_matches"].items())
        assert all(disposition["all_reference_matches"][key]>=value
                   for key,value in disposition["moving_reference_matches"].items())
    counts = ais["sparse_reference_source"]["stats"]["1"]
    assert ais["exact_4_connected_component_reference_count"] <= counts["locked_wet_grid_reference_count"]
    assert not ais["full_vessel_inventory_available"] and ais["no_reference_coordinates_saved"]
    print(json.dumps({name:{"bytes":(HERE/name).stat().st_size,"sha256":sha(name)} for name in (
        "PROTOCOL_ZH.md","study.py","prelock.json","blind.json","ais.json","RESULT_ZH.md","verify.py")},sort_keys=True))


if __name__=="__main__":
    verify()
