"""Reconcile the camera clock receipt with the fixed public catalogue and recalculate gaps."""
from datetime import datetime
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gap(a, b, x, y, padding=0):
    return max(0, (a - y).total_seconds() - padding, (x - b).total_seconds() - padding)


def receipt_ok(receipt):
    assert urlsplit(receipt["url"]).hostname == "stdpozpublicexportprd.blob.core.windows.net"
    assert not re.search(r"(?:\?|&)(?:sig|token|access_token|se|sv)=", receipt["url"], re.IGNORECASE)
    assert re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"])
    assert receipt["bytes"] > 0
    if receipt["status"] == 206:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", receipt["content_range"])
        assert match
        low, high, total = map(int, match.groups())
        assert 0 <= low <= high < total
        assert receipt["requested_range"] == f"bytes={low}-{high}"
        assert receipt["bytes"] == high - low + 1
    else:
        assert receipt["status"] == 200


def build_index(catalogue):
    expected = {}
    for event in catalogue["official_raw_metadata"]:
        ids = {record["name"] for source in event["results"] for record in source["matches"]}
        if ids and event["area"] != "Bornholm Energy Island":
            expected[event["day"], event["area"]] = ids
    return expected


def validate(data, catalogue):
    expected = build_index(catalogue)
    results = data["results"]
    assert len(results) == len(expected) == 9
    assert {(r["day"], r["area"]): {s["name"] for s in r["sar"]} for r in results} == expected
    assert sum(len(r["sar"]) for r in results) == 17
    assert data["acquisition_threshold_s"] == 180
    assert data["padding_when_camera_utc_unknown_s"] == 7200
    assert all(data[field] == 0 for field in ("movie_bytes_read", "ais_bytes_read", "raw_iq_bytes_read", "scoreable_new_field_count"))
    for event in results:
        receipt_ok(event["listing"])
        works = event["technical_flight_logs"]
        active = [work for work in works if work["included"]]
        assert all(work["survey_date"] == event["day"] for work in active)
        for work in works:
            receipt_ok(work["evidence"])
        ends = event["camera_sample_endpoints"]
        assert 0 < len(ends) <= 36
        for sample in ends + event["gnss_utc_endpoints"]:
            for receipt in sample["evidence"]:
                receipt_ok(receipt)
        first_on = min(datetime.fromisoformat(event["day"] + "T" + work["on_survey"]) for work in active)
        last_off = max(datetime.fromisoformat(event["day"] + "T" + work["off_survey"]) for work in active)
        first_cam = min(datetime.fromisoformat(sample["first"]) for sample in ends if sample["first"])
        last_cam = max(datetime.fromisoformat(sample["last"]) for sample in ends if sample["last"])
        bound = (min(first_on, first_cam), max(last_off, last_cam))
        assert list(map(datetime.isoformat, bound)) == event["camera_or_survey_bounds_as_printed"]
        rmc = [n for n in event["gnss_utc_endpoints"] if n["accepted_utc_rows"]]
        for scene in event["sar"]:
            pair = tuple(map(datetime.fromisoformat, (scene["utc_start"], scene["utc_stop"])))
            assert pair[0].date().isoformat() == event["day"]
            assert scene["camera_or_survey_as_printed_gap_s"] == gap(*pair, *bound)
            assert scene["camera_or_survey_plus_minus_two_hours_gap_s"] == gap(*pair, *bound, padding=7200)
            assert scene["survey_log_on_off_as_printed_gap_s"] == gap(*pair, first_on, last_off)
            if rmc:
                utc_bounds = (min(datetime.fromisoformat(n["first_utc"]) for n in rmc),
                              max(datetime.fromisoformat(n["last_utc"]) for n in rmc))
                assert scene["aircraft_gnss_sampled_utc_extent_gap_s"] == gap(*pair, *utc_bounds)
            else:
                assert scene["aircraft_gnss_sampled_utc_extent_gap_s"] is None
    print(f"Reconciled 9 area dates, 17 distinct RAW products and {sum(len(event['camera_sample_endpoints']) for event in results)} sampled files.")


if __name__ == "__main__":
    base = read(ROOT / "receipt.json")
    validate(base, read(ROOT.parent / "rfinject_danish_digital_ecology_aerial" / "receipt.json"))
    explicit = read(ROOT / "published_utc_review.json")
    gnss = read(ROOT / "utc_review.json")
    dates = {"2023-10-18", "2024-06-21"}
    assert {e["day"] for e in explicit} == {e["day"] for e in gnss} == dates
    assert {event["day"] for event in base["results"] if min(row["camera_or_survey_plus_minus_two_hours_gap_s"]
            for row in event["sar"]) <= 180} == dates
    for records, field, expected_gaps in [
        (explicit, "seconds_gap_to_count_extent", {"2023-10-18": 4465, "2024-06-21": 226}),
        (gnss, "gap_to_recovered_utc_records_s", {"2023-10-18": 2342, "2024-06-21": 743}),
    ]:
        for row in records:
            day = row["day"]
            event, = [event for event in base["results"] if event["day"] == day]
            bounds = tuple(datetime.fromisoformat(row[k]) for k in ("first_utc", "last_utc"))
            assert {scene["name"]: gap(datetime.fromisoformat(scene["utc_start"]),
                                      datetime.fromisoformat(scene["utc_stop"]), *bounds)
                    for scene in event["sar"]} == row[field]
            assert min(row[field].values()) == expected_gaps[day]
    for row in explicit:
        assert row["sheet"] == "Trip data" and row["row_count"] == 1
        assert all("UTC" in header for header in row["utc_headers"])
        receipt_ok(row["azure_listing"])
        receipt_ok(row["workbook"])
    assert {row["day"]: row["accepted_utc_rows"] for row in gnss} == {"2023-10-18": 104, "2024-06-21": 830}
    for row in gnss:
        assert row["all_rows_in_time_order"] and row["full_logger_bytes_read"]
        assert len(row["evidence"]) == 1
        receipt_ok(row["evidence"][0])
    print("Recomputed conservative and published UTC margins, including June 21 at 226 s. No full-water scene entered scoring.")
