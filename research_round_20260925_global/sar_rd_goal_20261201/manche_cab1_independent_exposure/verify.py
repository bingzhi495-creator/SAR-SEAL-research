"""Check the anonymous public CAB1 event-clock and vessel-weather receipt."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
result = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
cross = result["cross_event_evidence"]
noaa = result["icoads"]
maib = result["maib_occurrence_search"]
reports = result["french_public_reports"]

assert cross["cases"] == cross["unavailable_registration_count"] == 3
assert cross["cross"] == {"Jobourg": 3}
assert sum(cross["alert_method"].values()) == sum(cross["close_status"].values()) == 3
assert cross["published_ship_position_time_present_count"] == 0
assert maib["status"] == 200 and maib["published_reports_within_filter"] == 0
assert all(r["status"] == 200 and r["pages"] == r["pages_read"] for r in reports)
assert sum(r["pages_read"] for r in reports) == 93
assert len(cross["metadata_receipts"]) == 3
assert all(r["http"] == 200 and len(r["sha256"]) == 64 for r in cross["metadata_receipts"])
assert all(not r["pages_with_terms"]["27 décembre 2020"] for r in reports)
assert noaa["bytes"] == 4_733_214 and noaa["all_archive_rows"] == 166_923
assert noaa["day_exact_polygon_platform_count"] == {"5": 53, "6": 48}
assert noaa["day_bounds_platform_count"] == {"5": 69, "6": 48}
assert noaa["nominal_clock_uncertainty_seconds"] == 18
assert noaa["polygon_all_platform_reports_within_180_seconds"] == noaa["polygon_ship_reports_within_180_seconds"] == 0
assert noaa["nearest_polygon_ship_report_seconds"] == 419
assert len(noaa["potential_intersection_after_clock_quantization"]) == 3
assert all(row == {"total": 0, "ship_reports": 0} for row in noaa["potential_intersection_after_clock_quantization"].values())
assert [r["25"]["nearest_time_seconds"] for r in noaa["event_neighborhoods"]] == [419, 419, 4_019]
assert all(r["25"]["within_180_seconds"] == 0 for r in noaa["event_neighborhoods"])
assert result["independent_ship_positions_assignable_to_event_at_exposure"] == result["new_independent_scoring_area_km2"] == 0
print("Verified operation attributes, official scope and timing of the NOAA archive, and zero independent scoring admission.")
