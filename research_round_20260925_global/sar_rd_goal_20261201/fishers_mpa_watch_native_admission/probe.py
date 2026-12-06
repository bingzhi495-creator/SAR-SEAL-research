"""Audit survey-clock and Sentinel-1 IW RAW catalogue overlap without saving field rows."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from pypdf import PdfReader
import requests

SOURCE = "https://alligator-purple-r4ye.squarespace.com/s/SArnott-Final-MPA-Watch-report.pdf"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
UTC = timezone.utc
LOCAL = ZoneInfo("America/New_York")
DATE_KEY = r"\d{1,2}/\d{1,2}/\d{2,4}"
WATCH_ROW = re.compile(
    rf"({DATE_KEY})\s+(\d+)\s+(\d{{1,2}}:\d{{2}})\s+(\d{{1,2}}:\d{{2}})\s+(\d+)"
)
COUNT_ROW = re.compile(rf"({DATE_KEY})\s+(\d+)\s+([0-9][0-9 ]+)\s*$")
# Deliberately broad source-screening extent. A precise viewing footprint is unavailable.
RECTANGLE = "-72.1 41.15,-71.8 41.15,-71.8 41.4,-72.1 41.4,-72.1 41.15"


def read_public(url, cap, params=None):
    with requests.get(
        url, params=params, stream=True, timeout=(8, 30), auth=lambda request: request,
    ) as response:
        response.raise_for_status()
        body = response.raw.read(cap + 1, decode_content=True)
        assert len(body) <= cap
        return body, {"status": response.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest()}


def date_key(value):
    year_format = "%Y" if len(value.rsplit("/", 1)[-1]) == 4 else "%y"
    return datetime.strptime(value, f"%m/%d/{year_format}").date()


def observation_clock(day, value):
    return datetime.combine(day, datetime.strptime(value, "%H:%M").time(), tzinfo=LOCAL)


def read_observations():
    pdf, receipt = read_public(SOURCE, 5_000_000)
    doc = PdfReader(BytesIO(pdf))
    by_id = {}
    stats = {}
    for row in doc.pages[59].extract_text().splitlines():
        data = WATCH_ROW.search(row)
        if data is None:
            continue
        field_day, sample, start, end, duration = data.groups()
        day = date_key(field_day)
        assert sample not in by_id
        by_id[sample] = day, observation_clock(day, start), observation_clock(day, end), int(duration)
    for row in doc.pages[63].extract_text().splitlines():
        data = COUNT_ROW.search(row.strip())
        if data is None:
            continue
        field_day, sample, columns = data.groups()
        numbers = list(map(int, columns.split()))
        assert len(numbers) == 14 and sum(numbers[:-1]) == numbers[-1]
        assert sample not in stats and by_id[sample][0] == date_key(field_day)
        stats[sample] = numbers[-1]
    assert len(by_id) == len(stats) == 50 and by_id.keys() == stats.keys()
    observations = [(day, t0, t1, duration, stats[sample]) for sample, (day, t0, t1, duration) in by_id.items()]
    assert all(t0 <= t1 for _, t0, t1, _, _ in observations)
    root_names = doc.trailer["/Root"].get("/Names")
    return observations, {
        "report": receipt,
        "report_pages": len(doc.pages),
        "report_content_pages": {"clocks": 60, "boat_activity_count": 64},
        "sample_start_end_rows": len(observations),
        "local_date_count": len({row[0] for row in observations}),
        "sessions_by_year": dict(Counter(row[0].year for row in observations)),
        "rows_by_picture_caption_date_20190726": sum(str(row[0]) == "2019-07-26" for row in observations),
        "session_rows_with_boating_activity": sum(row[-1] > 0 for row in observations),
        "logged_boating_activity_count": sum(row[-1] for row in observations),
        "sessions_longer_than_60_minutes": sum(row[-2] > 60 for row in observations),
        "recorded_length_disagrees_with_end_minus_start": sum(
            abs((t1 - t0).total_seconds() - duration * 60) > 1 for _, t0, t1, duration, _ in observations
        ),
        "embedded_file_names_tree": bool(root_names and "/EmbeddedFiles" in root_names.get_object()),
    }


def utc(value):
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_catalogue(observations, year):
    year_rows = [row for row in observations if row[0].year == year]
    first = min(row[1] for row in year_rows).replace(hour=0, minute=0)
    until = max(row[2] for row in year_rows).replace(hour=0, minute=0) + timedelta(days=1)
    where = (
        "Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW__') and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({RECTANGLE}))') and "
        f"ContentDate/Start lt {utc(until)} and ContentDate/End ge {utc(first)}"
    )
    body, receipt = read_public(CDSE, 250_000, {
        "$select": "Name,ContentDate", "$filter": where, "$top": 500,
    })
    payload = json.loads(body)
    assert "@odata.nextLink" not in payload and len(payload["value"]) < 500
    products = []
    for item in payload["value"]:
        values = item["ContentDate"]
        start = datetime.fromisoformat(values["Start"].replace("Z", "+00:00"))
        stop = datetime.fromisoformat(values["End"].replace("Z", "+00:00"))
        products.append((item["Name"], start, stop))
    assert len(set(name for name, _, _ in products)) == len(products)
    return products, {"year": year, "matched_products": len(products), "query": receipt}


def interval_gap(left, right, start, stop):
    return max((left - stop).total_seconds(), (start - right).total_seconds(), 0)


def screen(observations, products):
    by_day = {}
    for name, start, stop in products:
        local_day = start.astimezone(LOCAL).date()
        same_day = [row for row in observations if row[0] == local_day]
        if not same_day:
            continue
        gap = min(interval_gap(t0, t1, start, stop) for _, t0, t1, _, _ in same_day)
        by_day.setdefault(local_day.isoformat(), []).append({
            "catalogue_granule": name, "start_utc": utc(start), "stop_utc": utc(stop),
            "nearest_same_day_survey_interval_gap_seconds": gap,
            "during_survey_intervals": sum(
                interval_gap(t0, t1, start, stop) == 0 for _, t0, t1, _, _ in same_day
            ),
            "within_180_seconds_including_during": sum(
                interval_gap(t0, t1, start, stop) <= 180 for _, t0, t1, _, _ in same_day
            ),
        })
    return {
        "catalogue_same_local_day": {day: sorted(rows, key=lambda row: row["start_utc"]) for day, rows in sorted(by_day.items())},
        "catalogue_same_local_day_products": sum(map(len, by_day.values())),
        "minimum_same_day_gap_seconds": min(
            (row["nearest_same_day_survey_interval_gap_seconds"] for rows in by_day.values() for row in rows),
            default=None,
        ),
        "pairs_inside_published_clock_interval": sum(
            row["during_survey_intervals"] for rows in by_day.values() for row in rows
        ),
        "pairs_at_most_180_seconds": sum(
            row["within_180_seconds_including_during"] for rows in by_day.values() for row in rows
        ),
    }


def main(destination):
    observations, source = read_observations()
    with ThreadPoolExecutor(max_workers=2) as executor:
        pages = list(executor.map(lambda year: read_catalogue(observations, year), (2019, 2020)))
    catalogue = screen(observations, [row for products, _ in pages for row in products])
    result = {
        "publisher_survey_appendix": source,
        "catalogue_filter": "Approximate broad rectangle, US local clocks assumed America/New_York.",
        "catalogue_query_receipts": [receipt for _, receipt in pages],
        "same_date_screen": catalogue,
        "individual_boat_acquisition_clocks_verified": False,
        "time_varying_visible_water_geometry_verified": False,
        "new_waveform_bytes_read": 0,
        "new_eligible_area_km2": 0,
        "new_eligible_capture_dates": 0,
        "original_field_rows_saved": False,
    }
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    main(parser.parse_args().output)
