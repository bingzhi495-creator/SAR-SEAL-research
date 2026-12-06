"""Independently reconcile both local public metadata receipt files."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import re

from shapely.geometry import box


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def evidence_ok(item):
    return item["status"] == 200 and item["bytes"] > 0 and re.fullmatch("[0-9a-f]{64}", item["sha256"])


def names(event):
    return {product["name"] for provider in event["results"] for product in provider["matches"]}


def seconds_gap(start, stop, clock_first, clock_last, clock_padding=0):
    clock_error = timedelta(seconds=clock_padding)
    zero = timedelta()
    return int(max(clock_first - clock_error - stop, start - clock_last - clock_error, zero).total_seconds())


screen = read("receipt.json")
clocks = read("bornholm_clock_receipt.json")
event_list = screen["official_raw_metadata"]
assert screen["parent_count"] == 145
assert len(event_list) == screen["distinct_date_area_events"] == 41
assert {(event["area"], event["day"]) for event in event_list} == {
    (report["area"], day) for report in screen["reports"] for day in report["date_strings"]}
assert len(screen["reports"]) == 5 and all(evidence_ok(report["evidence"]) for report in screen["reports"])
assert all(box(*screen["search_bounds"][report["area"]]).covers(box(*report["waypoint_bounds"]))
           for report in screen["reports"] if report["waypoint_bounds"])
assert {pair["product"].split("_")[-1] for pair in screen["parent_day_pairs"]} == {"E777", "3AED"}
assert all(not pair["intersection"] and not box(*pair["raw_bbox"]).intersects(box(*screen["search_bounds"][pair["area"]]))
           for pair in screen["parent_day_pairs"])
assert all(any(row["name"].endswith("_44A7") for row in check["matches"]) for check in screen["positive_control"])
providers = [provider for event in event_list for provider in event["results"]]
assert len(providers) == 82 and all(evidence_ok(provider["evidence"]) for provider in providers)
assert {api: sum(len(provider["matches"]) for provider in providers if api == provider["api"])
        for api in ("asf", "cdse")} == {"asf": 24, "cdse": 28}
assert len(set().union(*(names(event) for event in event_list))) == 28
assert screen["access"]["scoreable_new_field_count"] == 0
assert screen["access"]["new_independent_whole_field_score"] is None

bornholm = clocks["camera_sar_date_candidates"]
assert set(bornholm) == {event["day"] for event in event_list if event["area"] == "Bornholm Energy Island" and names(event)}
assert clocks["bornholm_dated_camera_folders"] == 17
assert evidence_ok(clocks["folder_readout"])
assert sum(day["camera_files"] for day in bornholm.values()) == clocks["total_paired_sidecars"] == 128
assert sum(day["camera_gps_row_count"] for day in bornholm.values()) == 523525
assert sum(receipt["bytes"] for day in bornholm.values() for receipt in day["gps_receipts"]) == clocks["sidecar_bytes"] == 41765950
gaps = {}
for value, info in bornholm.items():
    assert evidence_ok(info["catalogue_request"])
    assert len(info["gps_receipts"]) == info["camera_files"] == info["camera_sequences_with_gps"]
    assert all(evidence_ok(receipt) for receipt in info["gps_receipts"])
    assert {product["name"] for product in info["sar"]} == {
        name for event in event_list if event["area"] == "Bornholm Energy Island" and event["day"] == value for name in names(event)}
    first = datetime.fromisoformat(info["earliest_logged_camera_associated_time"])
    last = datetime.fromisoformat(info["latest_logged_camera_associated_time"])
    results = []
    for product in info["sar"]:
        start, stop = (datetime.fromisoformat(product[key]) for key in ("utc_start", "utc_stop"))
        assert first.date() == last.date() == start.date() == stop.date()
        assert seconds_gap(start, stop, first, last) == product["gap_as_printed_seconds"]
        pad = seconds_gap(start, stop, first, last, 7200)
        assert pad == product["gap_even_if_clock_shifted_two_hours_seconds"]
        results.append(pad)
    gaps[value] = min(results)
assert gaps == {"2021-11-27": 2358, "2021-12-19": 4387, "2022-01-10": 3577,
                "2022-10-09": 4741, "2023-02-22": 6671}
assert all(gap > 180 for gap in gaps.values()) and clocks["zero_within_plus_minus_180_s"]
assert clocks["aircraft_position_rows_released"] == clocks["movie_bytes_read"] == clocks["ais_bytes_read"] == 0
assert not clocks["official_native_payload_downloaded"]
print("Verified 41 survey days, two separated parent date matches, 28 newly screened native products, "
      "and 128 Bornholm camera sidecars with no candidate within 180 s of the padded clock envelopes.")
