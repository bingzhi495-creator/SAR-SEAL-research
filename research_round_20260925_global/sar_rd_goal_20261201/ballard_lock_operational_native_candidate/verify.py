"""Verify the public matched-lock clock and anonymous input qualification."""

from datetime import datetime
import json
from pathlib import Path


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


r = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
start, stop = map(utc, r["official_published_lock_occupancy"]["official_start_end_utc"])
assert (stop - start).total_seconds() == 24 * 60
assert r["official_report_rows"] == r["official_rows_with_start_and_end"] >= 500
assert 0 < r["official_recorded_recreational_group_rows"] < r["official_report_rows"]
assert r["mirror_archive_report_rows"] > r["official_report_rows"]
assert r["official_published_lock_occupancy"]["usace_number_of_barges_field"] == 1
assert r["official_published_lock_occupancy"]["recreational_aggregate_group"] is False
assert set(r["time_matched_products"]) == {"7D1D", "42DC"}
for pair in r["time_matched_products"].values():
    assert pair["official_lock_rows_covering_full_RAW_interval_count"] == 1
    first, last = map(utc, pair["asf_clock_utc"])
    assert start < first < last < stop
    assert abs((utc(pair["cdse_clock_utc"]["Start"]) - first).total_seconds()) < 0.001
    assert abs((utc(pair["cdse_clock_utc"]["End"]) - last).total_seconds()) < 0.001
vv, vh = [r["matched_focused_burst_polarizations"][p] for p in ("VV", "VH")]
assert vv["burst_id"] == vh["burst_id"] and vv["utc"] == vh["utc"]
assert start < utc(vh["utc"][0]) < utc(vh["utc"][1]) < stop
for key, source in r["anonymous_raw_checks"].items():
    if key.startswith("rfinject_"):
        assert source["assets_returned_in_named_tree"] == 0
    else:
        assert not any(hop["ZIP_signature"] for hop in source)
assert not r["tested_raw_payload_qualified"] and not r["complete_scene_reference_admitted"]
assert r["formal_scored_area_km2"] == 0 and r["independent_full_scene_score"] is None
print("Verified one public lock interval, its two same-pass RAW parents, and one focused dual-pol burst")
