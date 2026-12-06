"""Verify SHARK marine sampling times and coordinates against public Nordic RAW passes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import requests
from shapely.geometry import Point


API = "https://shark.smhi.se/api"
TYPE = "Physical and Chemical"
TARGETS = ("44A7", "C1E0", "2AE9", "5996")
TABLE = {"tableView": "sharkweb_overview", "headerLang": "internal_key"}
DOWNLOAD = dict(TABLE, delimiters="point-tab", lineEnd="unix", encoding="utf_8")
CAP = 8_000_000


def bounded(path, query=None, params=None, cap=CAP):
    payload = dict(query=query) if query is not None else None
    if params is not None:
        payload["params"] = params
    for attempt in range(3):
        try:
            with requests.request("GET" if payload is None else "POST", API + path, json=payload, stream=True,
                                  auth=lambda req: req, timeout=(6, 20), headers={"Accept-Encoding": "identity"}) as res:
                res.raise_for_status()
                body = res.raw.read(cap + 1, decode_content=True)
                if len(body) > cap:
                    raise ValueError("Body exceeds bounded anonymous read")
                return body, dict(url=API + path, request=payload, status=res.status_code,
                                  bytes=len(body), sha256=sha256(body).hexdigest())
        except requests.RequestException:
            if attempt == 2:
                raise


def samples(body):
    rows = list(csv.DictReader(StringIO(body.decode("utf-8-sig")), delimiter="\t"))
    positions = set()
    minute_precision = 0
    rejected = 0
    for row in rows:
        try:
            time = row["sample_time"].strip()
            if len(time) not in (5, 8):
                raise ValueError
            tag = datetime.fromisoformat(row["sample_date"] + "T" + time).replace(tzinfo=timezone.utc)
            lat = float(row["sample_latitude_dd"])
            lon = float(row["sample_longitude_dd"])
            if not -90 < lat < 90 or not -180 <= lon <= 180 or (lon, lat) == (0, 0):
                raise ValueError
        except (ValueError, AttributeError):
            rejected += 1
            continue
        is_minute = len(time) == 5
        minute_precision += is_minute
        positions.add((tag, lon, lat, is_minute))
    return rows, positions, rejected, minute_precision


def join(positions, start, stop, product):
    in_month = 0
    date_only = 0
    date_inside = 0
    near = 0
    near_inside = 0
    exact_inside = 0
    nearest = None
    for date, lon, lat, minute in positions:
        inside = product.covers(Point(lon, lat))
        same_date = date.date() == start.date()
        date_only += same_date
        date_inside += same_date and inside
        in_month += inside
        delta = min(abs((date - start).total_seconds()), abs((date - stop).total_seconds()))
        if start <= date <= stop:
            delta = 0
        rounded = 59 if minute else 0
        near += delta <= 180 + rounded
        near_inside += inside and delta <= 180 + rounded
        exact_inside += inside and delta <= rounded
        if inside and (nearest is None or delta < nearest):
            nearest = delta
    return dict(monthly_positions_inside_raw=in_month, same_day_positions=date_only, same_day_positions_inside_raw=date_inside,
                near_clock_positions=near, near_clock_and_inside_raw=near_inside,
                exact_raw_interval_inside_including_minute_tolerance=exact_inside, nearest_inside_time_distance_s=nearest)


def screen(product, footprint, start, stop):
    year, month = start.year, start.month
    query = dict(fromYear=year, toYear=year, months=[month], dataTypes=[TYPE])
    listing, listing_receipt = bounded("/sample/dataset", query, cap=30_000)
    catalogue = json.loads(listing)["datasets"]
    count, count_receipt = bounded("/sample/count", query, TABLE, cap=10_000)
    expected = int(json.loads(count))
    if not expected and not catalogue:
        return dict(product=product, source_datasets=[], official_row_count=0, published_positions=None,
                    source_responses=[listing_receipt, count_receipt], unavailable_in_selected_release=True)
    data, data_receipt = bounded("/sample/download", query, DOWNLOAD)
    rows, positions, bad, minute = samples(data)
    if len(rows) != expected or {r["dataset_name"] for r in rows} != {record["value"] for record in catalogue}:
        raise ValueError("Data row or dataset counts disagree with the anonymous catalogue")
    return dict(product=product, source_datasets=[record["value"] for record in catalogue], official_row_count=expected,
                rows_by_dataset=dict(Counter(row["dataset_name"] for row in rows)), invalid_time_or_position_rows=bad,
                rows_minute_precision=minute, distinct_positions=len(positions), published_positions=join(positions, start, stop, footprint),
                source_responses=[listing_receipt, count_receipt, data_receipt], unavailable_in_selected_release=False)


def run(cache):
    import runpy

    public = Path(__file__).resolve().parents[1]
    helpers = runpy.run_path(str(public / "sarfish_holdout_honduras_reference" / "probe.py"))
    archive = helpers["registry"](cache)
    jobs = {}
    for suffix in TARGETS:
        product, = [name for name in archive if name.endswith("_" + suffix)]
        _, start, stop = helpers["parse"](product)
        jobs[suffix] = (product, archive[product], helpers["utc"](start), helpers["utc"](stop))
    with ThreadPoolExecutor(4) as pool:
        pending = {suffix: pool.submit(screen, *case) for suffix, case in jobs.items()}
        reports = {suffix: task.result() for suffix, task in pending.items()}
    return dict(source=API, datatype=TYPE, cautious_near_interval_s=180, rounded_minute_extra_s=59, passes=reports,
                new_raw_echo_bytes=0, saved_sample_coordinate_rows=0, formal_confirmation_scored=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args.cache), indent=2, allow_nan=False) + "\n", encoding="utf-8")
