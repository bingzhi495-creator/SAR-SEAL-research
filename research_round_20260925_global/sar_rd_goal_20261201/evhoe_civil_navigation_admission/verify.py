"""Verify aggregate EVHOE admission from the saved public responses."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("admission.json")
d = json.loads(path.read_bytes())
assert d["parent_catalogue"]==145 and d["parent_product"].endswith("_82C1")
assert [datetime.fromisoformat(dt).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for dt in d["parent_time_utc"]] == ["2020-12-03 18:06:16","2020-12-03 18:06:48"]
for key, count in (("nvi", 500), ("met", 501)):
    table = d["tables"][key]
    assert table["fields"]==["latitude","longitude"] and not table["public_track_vertex_times"]
    assert table["vertices"]==count and table["vertices_in_parent"]==26
    assert table["chord_geometry_intersects_nominal_parent"]
ices = d["ices"]
assert (ices["valid_rows"],ices["target_day_rows"],ices["nearest_day_haul_range_s"])==(156,4,8656)
assert ices["any_vessel_endpoint_or_chord_intersection_rows"]==7
assert all(ices[key]==0 for key in ("exact_time_rows","rows_with_59_second_rounding",
                                   "same_day_vessel_endpoint_or_chord_intersection_rows",
                                   "joint_59s_time_and_geometry_rows"))
assert d["obis"]["obis_day"]["advertised_total"] == 0
assert d["obis"]["obis_control_2020"]["advertised_total"] > 0
assert d["public_data_basket"]["submitted"] is False
assert all(d[key]==0 for key in ("navigation_payload_points_read","radar_waveform_bytes_read",
                                 "independent_complete_scene_labels","admitted_positive_ship_pairs"))
assert all(row["bytes"]<=row["max_bytes"] and len(row["sha256"])==64 for row in d["receipts"].values())
print("verified: 82C1, 156 EVHOE haul rows, 500/501 untimed vertices, 0 admitted independent pairs")
