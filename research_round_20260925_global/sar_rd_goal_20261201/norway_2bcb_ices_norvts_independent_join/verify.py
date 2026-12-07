"""Verify public-source count, attachment and scope of this frozen aggregate receipt."""

import json
from pathlib import Path


r = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
assert r["raw_name"].endswith("_2BCB")
assert r["ices_haul_records_returned"] == 561 and r["ices_invalid_time_or_position"] == 0
assert r["ices_distinct_in_survey_platform_codes"] == 4
for key, expected in [("ices_all_platforms", (561, 33, 1, 87)), ("ices_brennholm_field_code_58BQ", (163, 12, 0, 2761))]:
    source = r[key]
    month, day, near_clock, gap = expected
    assert source["month_records"] == month and source["target_day_records"] == day
    assert source["raw"]["near_time_anywhere"] == near_clock
    assert source["raw"]["closest_target_day_minutes_time_gap_s"] == gap
    for scope in ("raw", "group_21_vh"):
        band = source[scope]
        assert band["inside_footprint_any_survey_day"] == band["inside_footprint_target_day"] == 0
        assert band["near_time_and_footprint"] == band["inside_footprint_at_nominal_minute_start_in_exact_raw_clock"] == 0
for month, count in {"2019-06-10": 0, "2019-06": 15, "2024-06-10": 1, "2024-06": 40}.items():
    item = r["norvts_operational_event_queries"][month]
    assert item["service_success"] and item["national_public_events"] == count
    assert item["anonymous_receipt"]["status"] == 200
    assert sum(item["date_string_diagnostics"].values()) == count
assert r["coordinates_or_individual_record_identifiers_saved"] is False
assert r["precise_echo_aligned_vessel_reference_count"] == r["formal_scored_area_km2"] == 0
assert r["independent_full_scene_score"] is None and r["complete_scene_census_admitted"] is False
print("Verified ICES measured hauls, the named campaign, NorVTS controls, and both time/space scopes")
