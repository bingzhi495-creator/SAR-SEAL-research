"""Independently check stored document values and aggregate scope accounting."""

import json
from math import isclose
from pathlib import Path


r = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
assert r["raw_name"].endswith("_2BCB") and "_031DC6_" in r["burst_slc_parent"]
assert r["vms_source"]["status"] == 200 and r["vms_source"]["body_bytes"] == 44_673_846
assert r["archive_uncompressed_csv_bytes"] == 586_987_195
assert r["csv_aggregates"]["annual_rows"] == 3_741_753
assert r["csv_aggregates"]["target_day_rows"] == 10_644
assert r["csv_aggregates"]["valid_distinct_day_position_rows"] == 10_408
for key, expected in [("mother", (783, 6, 0, 36, 27.0)), ("burst_12_vh", (46, 1, 0, 3, 131.397475))]:
    source = r["matched_scopes"][key]
    day, extended, exact, day_calls, min_gap = expected
    assert source["position_rows"] == {"day": day, "extended": extended, "exact": exact}
    assert source["distinct_vessel_calls"] == {"day": day_calls, "extended": extended, "exact": exact}
    assert isclose(source["minimum_time_gap_s_for_in_footprint_fix"], min_gap)
    assert source["extended_window_fixes_max_time_gap_s"] <= r["node_window_extension_each_side_seconds"]
for radius in ("5", "10", "20"):
    site = r["node_1_station_proximity_km"][radius]
    assert site["distinct_vessel_calls"]["extended"] == site["distinct_vessel_calls"]["exact"] == 0
assert r["within_20km_of_node_1_and_bracket_within_hour_each_side_distinct_vessel_calls"] == 1
assert r["closest_fix_km_from_node_within_burst_extended_window_globally"] > 20
assert r["interpolation_used"] is r["individual_positions_or_keys_saved"] is False
assert r["complete_scene_reference_admitted"] is False and r["independent_full_scene_score"] is None
print("Verified archive counts, mother/burst matches, station-distance and claim boundaries")
