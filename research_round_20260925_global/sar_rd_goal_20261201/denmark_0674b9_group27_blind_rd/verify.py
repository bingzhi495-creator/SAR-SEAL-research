"""Check the committed public receipts without reopening echoes or AIS."""
import json
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def read(name):
    raw = (HERE / name).read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


p, psha = read("prelock.json")
b, bsha = read("blind.json")
a, asha = read("ais.json")
require(p["protocol_sha256"] == digest(HERE/"PROTOCOL.md"), "Protocol hash differs")
require(p["executable_sha256"] == digest(HERE/"study.py"), "Study hash differs")
require(p["original_statistic_code_sha256"] == digest(BASE/"denmark_0674b9_signal_background_transfer"/"transfer.py"),
        "Original transfer source hash differs")
require(p["original_search_nms_code_sha256"] == digest(BASE/"norway_06685c_blind_OS_CFAR"/"detect.py"),
        "Original OS/NMS source hash differs")
require(b["preregistered_plan_sha256"] == psha and a["blind_sha256"] == bsha, "Audit order hash differs")
require(not p["reference_or_wave_data_read"] and not b["reference_data_read_before_scoring"],
        "A prior lock has an invalid admission state")
w = b["per_window"]
pp = p["raw_plan_by_window"]
require(set(w) == set(pp) and set(w).issubset(map(str,p["selected_rows"])), "Measured windows differ")
require(len(w) == b["native_echo_windows_read"] and len(p["selected_rows"]) == b["total_registered_windows"] == 16,
        "Window counts differ")
require(sum(v["number_full_native_range_cells"] for v in w.values()) == b["conditional_grid_cells"] ==
        p["conditional_geometry_cells"] == p["cells_with_full_predeclared_OS_before_echo_read"] == 2366,
        "Area counts differ")
require(b["conditional_search_area_km2"] == p["conditional_geometry_area_km2"] == 147.875, "Area differs")
require(all(v["objects"] == pp[s]["objects"] and v["number_full_native_range_cells"] == pp[s]["cells"]
            and v["score_exact_under_measured_slice"] for s,v in w.items()), "Unverified wave window")
require(sum(v["objects"] for v in w.values()) == b["actual_original_rfinject_echo_objects"] ==
        p["planned_raw_objects"], "Wave count differs")
require(sum(v["actual_echo_bytes"] for v in w.values()) == b["actual_compressed_echo_bytes"] ==
        p["planned_public_echo_bytes"] <= p["fixed_wave_budget_bytes"], "Wave byte budget differs")
d = b["dedup"]
require(sum(v["pre_dedup_candidates"] for v in w.values()) == d["before_native_dedup"] ==
        d["identical_native_peak_suppressed"] + d["spatially_suppressed"] + d["final_blind_alerts"],
        "Dedup arithmetic differs")
require(b["alerts_per_conditional_km2"] == d["final_blind_alerts"] / b["conditional_search_area_km2"],
        "Alert density differs")
require(a["official_authority"]["live_directory_network_bytes"] == 133 and
        a["official_authority"]["sum_bytes_official_archive"] == 549963316, "Official day source differs")
require(not a["complete_vessel_population_denominator"] and not a["actual_precision_recall_false_alarm_rate_scored"],
        "Reference scope differs")
for radius in ("120","200","240"):
    require(a["moving_matches_at_radius_m"][radius] <= a["moving_at_least_1_kn"] <= a["all_qualified_reference_identities"],
            "Motion scope differs")
    require(a["match_whole_scope_at_radius_m"][radius] <= a["all_qualified_reference_identities"] and
            a["unresolved_alerts_after_all_reference_match_at_radius_m"][radius] ==
            d["final_blind_alerts"] - a["match_whole_scope_at_radius_m"][radius],
            "Unresolved alert accounting differs")
print("Verified locked inputs, native-search support, distinct alert stages and anonymous reference accounting.")
print(json.dumps({"prelock":psha, "blind":bsha, "ais":asha}, sort_keys=True))
