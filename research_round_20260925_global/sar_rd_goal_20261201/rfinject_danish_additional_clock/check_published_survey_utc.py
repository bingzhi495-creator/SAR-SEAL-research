"""Read civilian flight survey effort timing columns, excluding observation records."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import openpyxl

from probe import BASE, get, list_day, second_gap


ROOT = Path(__file__).resolve().parent
DAYS = ("2023-10-18", "2024-06-21")


def as_clock(date, cell):
    if isinstance(cell, datetime):
        if cell.date() == date:
            return cell
        return datetime.combine(date, cell.time()) if cell.year < 1901 else None
    if isinstance(cell, time):
        return datetime.combine(date, cell)
    if isinstance(cell, str):
        try:
            return datetime.combine(date, time.fromisoformat(cell.strip()))
        except ValueError:
            return None
    return None


def read_workbook(item):
    day = item["day"]
    date = datetime.fromisoformat(day).date()
    site = item["portal_container"]
    prefix = parse_qs(urlsplit(item["listing"]["url"]).query)["prefix"][0]
    obs = prefix.split("/Zone71_")[0].removesuffix("_RAW") + "_OBS/"
    rows, listing = list_day(site, obs)
    (path, byte_count), = [(name, size) for name, size in rows.items()
                           if f"_M{day[5:7]}_" in name and name.lower().endswith(".xlsx")]
    if byte_count > 12_000_000:
        raise ValueError("Processed survey workbook exceeds bounded size")
    body, evidence = get(BASE + site + "/" + quote(path), byte_count)
    if len(body) != byte_count:
        raise ValueError("Processed survey workbook does not match published byte count")
    workbook = openpyxl.load_workbook(BytesIO(body), read_only=True, data_only=True)
    try:
        sheet = workbook["Trip data"]
        if sheet.max_row is None or sheet.max_row > 150:
            raise ValueError("Unexpected technical trip worksheet extent")
        start_header, stop_header = sheet["Q2"].value, sheet["R2"].value
        if not all(isinstance(value, str) and "utc" in value.lower() for value in (start_header, stop_header)):
            raise ValueError("Explicit UTC acquisition fields unavailable")
        times = []
        for row in sheet.iter_rows(min_row=3, min_col=17, max_col=18, values_only=True):
            start, stop = (as_clock(date, value) for value in row)
            if start and stop and start <= stop:
                times.append((start, stop))
        if not times:
            raise ValueError("No date-aligned start/end values in designated UTC columns")
        first, last = min(start for start, _ in times), max(stop for _, stop in times)
        gaps = {}
        for scene in item["sar"]:
            raw_pair = (datetime.fromisoformat(scene["utc_start"]), datetime.fromisoformat(scene["utc_stop"]))
            gaps[scene["name"]] = second_gap(*raw_pair, first, last)
        return dict(day=day, sheet="Trip data", utc_headers=[start_header, stop_header], row_count=len(times),
                    first_utc=first.isoformat(), last_utc=last.isoformat(), seconds_gap_to_count_extent=gaps,
                    azure_listing=listing, workbook=evidence)
    finally:
        workbook.close()


if __name__ == "__main__":
    source = json.loads((ROOT / "receipt.json").read_text(encoding="utf-8"))
    cases = [item for item in source["results"] if item["day"] in DAYS]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(read_workbook, cases))
    (ROOT / "published_utc_review.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                                      encoding="utf-8")
    for item in results:
        print(item["day"], item["row_count"], item["first_utc"], item["last_utc"],
              min(item["seconds_gap_to_count_extent"].values()))
