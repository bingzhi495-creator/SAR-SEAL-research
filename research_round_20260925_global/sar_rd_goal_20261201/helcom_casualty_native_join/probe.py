"""Join anonymous HELCOM casualty observations to the ordinary RAW geometry inventory."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from math import asin, cos, isfinite, radians, sin, sqrt
from pathlib import Path
import json
import runpy

import requests
from shapely.geometry import Point
from shapely.ops import nearest_points


LAYER = "https://maps.helcom.fi/arcgis/rest/services/MADS/Shipping/MapServer/325"
WHERE = "Year>=2019"
FIELDS = "OBJECTID,Country,Year,Date,Time,Acc_Type,Latitude,Longitude"
CLOCKS = ("%I:%M:%S %p", "%I:%M %p", "%H.%M.%S", "%H:%M:%S", "%H:%M", "%H.%M")
OFFSETS = (0, 1, 2, 3)
WINDOW_SECONDS = 300


def event_clock(text):
    if not text:
        return None, None
    for clock_format in CLOCKS:
        try:
            return datetime.strptime(text.strip(), clock_format).time(), clock_format
        except ValueError:
            continue
    return None, None


def kilometres(point, edge):
    start_lat = radians(point.y)
    end_lat = radians(edge.y)
    latitude_delta = end_lat - start_lat
    longitude_delta = radians(edge.x - point.x)
    arc = sin(latitude_delta / 2) ** 2 + cos(start_lat) * cos(end_lat) * sin(longitude_delta / 2) ** 2
    return 2 * 6371.0088 * asin(min(1, sqrt(arc)))


def public_json(get, params, limit):
    from hashlib import sha256

    with get(f"{LAYER}/query", params=params, auth=lambda request: request, stream=True, timeout=(7, 20),
             headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        body = response.raw.read(limit + 1, decode_content=True)
        provenance = dict(url=response.url, status=response.status_code, bytes=len(body), sha256=sha256(body).hexdigest())
    if len(body) > limit:
        raise ValueError("The anonymous source exceeded the bounded response budget")
    payload = json.loads(body)
    if "error" in payload or payload.get("exceededTransferLimit", False):
        raise ValueError("The source did not provide a complete result")
    return payload, provenance


def run(cache, get=requests.get):
    public_root = Path(__file__).resolve().parents[1]
    helpers = runpy.run_path(str(public_root / "sarfish_holdout_honduras_reference" / "probe.py"))
    products = []
    for product, footprint in helpers["registry"](cache).items():
        _, start, stop = helpers["parse"](product)
        products.append((product, footprint, helpers["utc"](start), helpers["utc"](stop)))

    common = dict(f="json", where=WHERE)
    feature_query = dict(common, outFields=FIELDS, returnGeometry="false", orderByFields="OBJECTID", resultRecordCount=5000)
    with ThreadPoolExecutor(max_workers=2) as pool:
        count_result = pool.submit(public_json, get, dict(common, returnCountOnly="true"), 2000)
        layer, request_receipt = public_json(get, feature_query, 550_000)
        count, count_receipt = count_result.result()
    rows = [feature["attributes"] for feature in layer["features"]]
    if count["count"] != len(rows) or len({row["OBJECTID"] for row in rows}) != len(rows):
        raise ValueError("Record cardinality does not agree with the independent count query")

    totals, formats, years, parsed_by_year = Counter(), Counter(), Counter(), Counter()
    dated_objects, date_close_objects, same_date_products, geography_products = set(), set(), set(), set()
    time_close_pairs = set()
    nearest = None
    for row in rows:
        years[row["Year"]] += 1
        time, clock_format = event_clock(row["Time"])
        formats[clock_format or ("unparsed" if row["Time"] else "absent")] += 1
        if time is not None:
            parsed_by_year[row["Year"]] += 1
        if row["Date"] is None:
            continue
        date = datetime.fromtimestamp(row["Date"] / 1000, tz=timezone.utc)
        if date.year != row["Year"] or any((date.hour, date.minute, date.second, date.microsecond)):
            raise ValueError("The reported date is not a midnight calendar-date field")
        dated_objects.add(row["OBJECTID"])
        latitude, longitude = row["Latitude"], row["Longitude"]
        if (latitude is None or longitude is None or not isfinite(latitude) or not isfinite(longitude)
                or not -90 < latitude < 90 or not -180 <= longitude <= 180 or (latitude, longitude) == (0, 0)):
            continue
        totals["dated_and_valid_coordinate_records"] += 1
        point = Point(longitude, latitude)
        for product, footprint, start, stop in products:
            day_difference = abs((date.date() - start.date()).days)
            if day_difference > 1:
                continue
            totals["adjacent_nominal_date_pairs"] += 1
            date_close_objects.add(row["OBJECTID"])
            if day_difference == 0:
                same_date_products.add(product)
                totals["same_nominal_date_pairs"] += 1
            inside = footprint.covers(point)
            if inside:
                geography_products.add(product)
                totals["adjacent_nominal_date_inside_footprint_pairs"] += 1
            offset_gaps = {}
            if time is not None:
                for offset in OFFSETS:
                    timestamp = datetime.combine(date.date(), time, tzinfo=timezone.utc) - timedelta(hours=offset)
                    difference = start - timestamp if timestamp < start else max(timestamp - stop, timedelta(0))
                    offset_gaps[str(offset)] = difference.total_seconds()
                if min(offset_gaps.values()) <= WINDOW_SECONDS:
                    time_close_pairs.add((product, row["OBJECTID"]))
                    totals["inside_and_clock_close_pairs"] += inside
            gap = kilometres(point, nearest_points(point, footprint)[1])
            if nearest is None or gap < nearest["distance_km_to_planar_nearest_wgs84_boundary"]:
                nearest = dict(raw_product=product, event_month=date.strftime("%Y-%m"), event_type=row["Acc_Type"],
                               gap_in_reported_calendar_days=day_difference,
                               distance_km_to_planar_nearest_wgs84_boundary=gap,
                               nearest_seconds_for_each_assumed_clock_offset=offset_gaps)

    keys = ("dated_and_valid_coordinate_records", "adjacent_nominal_date_pairs", "same_nominal_date_pairs",
            "adjacent_nominal_date_inside_footprint_pairs", "inside_and_clock_close_pairs")
    return dict(source=LAYER, count_query=count_receipt, feature_query=request_receipt, event_rows=len(rows),
                distinct_objects=len(rows), kinds=dict(Counter(row["Acc_Type"] for row in rows)), rows_by_year=dict(years),
                dated_objects=len(dated_objects), parsed_clocks_by_year=dict(parsed_by_year), clock_formats=dict(formats),
                raw_products=len(products), clock_sensitivity=dict(assumed_utc_plus_hours=OFFSETS,
                added_seconds_either_side_of_raw_interval=WINDOW_SECONDS, close_pairs=len(time_close_pairs)),
                joined_distinct_event_records_within_one_nominal_day=len(date_close_objects),
                raw_products_with_same_nominal_day=len(same_date_products),
                raw_products_spatially_covered_within_one_nominal_day=len(geography_products),
                checks={key: totals[key] for key in keys}, closest_calendar_join=nearest,
                new_native_burst_bytes=0, new_admissible_references=totals["inside_and_clock_close_pairs"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path, help="ordinary 145-product catalogue cache")
    cli.add_argument("--out", type=Path)
    options = cli.parse_args()
    result = json.dumps(run(options.cache), indent=2, ensure_ascii=False) + "\n"
    if options.out:
        options.out.write_text(result, encoding="utf-8")
    else:
        print(result)
