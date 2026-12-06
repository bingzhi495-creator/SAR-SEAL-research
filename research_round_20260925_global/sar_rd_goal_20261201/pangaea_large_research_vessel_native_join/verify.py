"""Check the saved public aggregate without opening any navigation tables or live data."""

from pathlib import Path
import json


data = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
rows = data["comparisons"]
measured = [row for row in rows if row["paired_measurement"] is not None]
assert len(rows) == data["selected_parent_track_pairs"] == 21
assert len({(row["doi"], row["parent"]) for row in rows}) == len(rows)
assert data["complete_position_tables"] == len(measured)
assert all(row["position_table"]["complete_timestamped_table_parsed"] == (row["paired_measurement"] is not None) for row in rows)
assert data["position_records_parsed"] == sum(row["position_table"]["position_records"] for row in measured)
for key, column in {
    "near_time_regardless_geography_positions": "in_parent_window_plus_minus_3min_regardless_of_geography",
    "in_nominal_footprint_any_track_day_positions": "in_parent_footprint_any_track_day",
    "both_near_time_and_in_nominal_footprint_positions": "in_parent_window_plus_minus_3min_and_parent_footprint",
    "exact_time_and_nominal_footprint_positions": "in_exact_parent_time_and_footprint",
}.items():
    assert data[key] == sum(row["paired_measurement"][column] for row in measured)
for suffix, doi in [("44A7", "982602"), ("D14F", "939440"), ("2BCB", "904054")]:
    row = next(row for row in measured if row["parent"].endswith(suffix) and row["doi"] == doi)
    assert row["position_table"]["status"] == 200
    assert row["position_table"]["position_records"] > 0
    assert row["paired_measurement"]["in_parent_window_plus_minus_3min_regardless_of_geography"] > 0
    assert row["paired_measurement"]["in_parent_window_plus_minus_3min_and_parent_footprint"] == 0
pelagia = data["pelagia_public_events"]
assert pelagia["parsed"] and pelagia["parent"].endswith("D14F")
assert pelagia["events_with_acquisition_utc_dates"] > 0
assert pelagia["same_day_events_in_nominal_parent_footprint"] == 0
assert pelagia["event_time_field_used_for_minute_match"] is False
assert 0 < data["fetched_response_body_bytes_this_run_including_retries"] < 50 * 1024 * 1024
assert data["independent_full_scene_score"] is None
assert data["vessel_census_admitted"] is data["complete_footprint_reference_admitted"] is False
print(f"verified {len(measured)}/{len(rows)} position tables and the independent Pelagia event inventory")
