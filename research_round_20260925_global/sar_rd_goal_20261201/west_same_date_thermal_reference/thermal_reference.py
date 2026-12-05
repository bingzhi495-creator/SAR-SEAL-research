"""Stream public standard FIRMS tables for three ordinary West development dates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from pathlib import Path

from pyproj import Geod
import requests
from shapely.geometry import Point, Polygon


FIRMS = "https://firms.modaps.eosdis.nasa.gov/data/country"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
SENSORS = ("viirs-snpp", "viirs-jpss1")
PRODUCTS = {
    "2020-07-24": "G1908898077-ASF",
    "2020-08-24": "G1931455982-ASF",
    "2020-09-10": "G1939428191-ASF",
}
GEOD = Geod(ellps="WGS84")
COUNTS = (
    "three_day_national_rows", "same_day_national_rows", "same_day_national_offshore",
    "three_day_bbox_rows", "three_day_bbox_offshore", "three_day_polygon_rows",
    "same_day_polygon_rows", "within_3h_polygon_rows", "within_5min_polygon_rows",
    "three_day_polygon_offshore", "same_day_polygon_offshore", "within_3h_polygon_offshore",
    "within_5min_polygon_offshore", "same_day_polygon_high_offshore",
)


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def catalogue():
    records = {}
    for day, concept in PRODUCTS.items():
        response = requests.get(CMR, params={"concept_id": concept},
                                timeout=(8, 20), allow_redirects=False)
        response.raise_for_status()
        items = response.json()["items"]
        if response.status_code != 200 or len(items) != 1:
            raise ValueError(f"Expected one public record for {concept}")
        item = items[0]
        if item["meta"]["concept-id"] != concept:
            raise ValueError(f"Wrong concept returned for {concept}")
        umm = item["umm"]
        extent = umm["TemporalExtent"]["RangeDateTime"]
        first = utc(extent["BeginningDateTime"])
        last = utc(extent["EndingDateTime"])
        if first.date().isoformat() != day or not first < last:
            raise ValueError(f"Unexpected date on public geometry for {concept}")
        horizontal = umm["SpatialExtent"]["HorizontalSpatialDomain"]
        outlines = horizontal["Geometry"]["GPolygons"]
        if len(outlines) != 1:
            raise ValueError(f"Expected one footprint for {concept}")
        points = outlines[0]["Boundary"]["Points"]
        polygon = Polygon([(pt["Longitude"], pt["Latitude"]) for pt in points])
        if not polygon.is_valid:
            raise ValueError(f"Invalid footprint for {concept}")
        records[day] = (first, last, polygon)
    return records


class ByteCounter(io.RawIOBase):
    def __init__(self, upstream):
        self.upstream = upstream
        self.count = 0
        self.digest = sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.upstream.read(len(buffer))
        self.count += len(data)
        self.digest.update(data)
        buffer[:len(data)] = data
        return len(data)


def observation_clock(row):
    hhmm = int(row["acq_time"])
    day = date.fromisoformat(row["acq_date"])
    return datetime(day.year, day.month, day.day, hhmm // 100, hhmm % 100,
                    tzinfo=timezone.utc)


def load_firms(sensor, records):
    url = f"{FIRMS}/{sensor}/2020/{sensor}_2020_Nigeria.csv"
    bands = {day: {"range": Counter(dict.fromkeys(COUNTS, 0)), "water": [], "nearest_water": None}
             for day in records}
    windows = {day: ((first.date() - timedelta(days=3)).isoformat(),
                     (last.date() + timedelta(days=3)).isoformat(), polygon.bounds)
               for day, (first, last, polygon) in records.items()}
    annual_types = Counter()
    date_backtracks = 0
    previous_date = ""
    with requests.get(url, stream=True, allow_redirects=False,
                      headers={"Accept-Encoding": "identity"}, timeout=(8, 35)) as response:
        response.raise_for_status()
        if response.status_code != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("Need the full publicly served CSV with identity encoding")
        limit = int(response.headers["Content-Length"])
        if not 1024 < limit < 60 * (1 << 20):
            raise ValueError("Unexpected sizes for annual NASA standard CSV")
        wire = ByteCounter(response.raw)
        buffer = io.BufferedReader(wire)
        with io.TextIOWrapper(buffer, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = {"latitude", "longitude", "acq_date", "acq_time", "confidence", "type"}
            if not fields.issubset(reader.fieldnames):
                raise ValueError("Missing standard archive FIRMS columns")
            for row in reader:
                category = int(row["type"])
                annual_types[category] += 1
                row_date = row["acq_date"]
                date_backtracks += row_date < previous_date
                previous_date = row_date
                for day, (first, last, polygon) in records.items():
                    from_date, to_date, bounds = windows[day]
                    if not from_date <= row_date <= to_date:
                        continue
                    counts = bands[day]["range"]
                    longitude, latitude = float(row["longitude"]), float(row["latitude"])
                    counts["three_day_national_rows"] += 1
                    if row_date == day:
                        counts["same_day_national_rows"] += 1
                        counts["same_day_national_offshore"] += category == 3
                    west, south, east, north = bounds
                    if not (west <= longitude <= east and south <= latitude <= north):
                        continue
                    counts["three_day_bbox_rows"] += 1
                    counts["three_day_bbox_offshore"] += category == 3
                    if not polygon.covers(Point(longitude, latitude)):
                        continue
                    counts["three_day_polygon_rows"] += 1
                    if row_date == day:
                        counts["same_day_polygon_rows"] += 1
                    clock = observation_clock(row)
                    lag = max((first - clock).total_seconds(), (clock - last).total_seconds(), 0)
                    counts["within_3h_polygon_rows"] += lag <= 10800
                    counts["within_5min_polygon_rows"] += lag <= 300
                    if category != 3:
                        continue
                    counts["three_day_polygon_offshore"] += 1
                    counts["same_day_polygon_offshore"] += row_date == day
                    counts["within_3h_polygon_offshore"] += lag <= 10800
                    counts["within_5min_polygon_offshore"] += lag <= 300
                    counts["same_day_polygon_high_offshore"] += row_date == day and row["confidence"] == "h"
                    bands[day]["water"].append((longitude, latitude, clock, sensor))
                    nearest = bands[day]["nearest_water"]
                    if nearest is None or lag < nearest[0]:
                        bands[day]["nearest_water"] = (lag, clock.isoformat())
        if wire.count != limit:
            raise ValueError("Public CSV receipt did not cover the entire advertised archive")
        receipt = dict(url=url, bytes=wire.count, sha256=wire.digest.hexdigest(),
                       date_backtracks=date_backtracks, annual_rows=sum(annual_types.values()),
                       annual_type_counts=dict(sorted(annual_types.items())))
    return receipt, bands


def summary(output):
    records = catalogue()
    with ThreadPoolExecutor(max_workers=2) as pool:
        sensors = list(pool.map(lambda name: load_firms(name, records), SENSORS))
    dates = {}
    for day, (first, last, _) in records.items():
        observations = [obs for _, bands in sensors for obs in bands[day]["water"]]
        supported = []
        for lon, lat, clock, _ in observations:
            if clock.date().isoformat() != day:
                continue
            earlier, later = set(), set()
            for x, y, other, _ in observations:
                if other.date() == clock.date() or GEOD.inv(lon, lat, x, y)[2] > 500:
                    continue
                (earlier if other < clock else later).add(other.date())
            if earlier or later:
                supported.append((earlier, later))
        dates[day] = dict(
            nominal_cmr_concept=PRODUCTS[day], acquisition=[first.isoformat(), last.isoformat()],
            counts={name: dict(sorted(bands[day]["range"].items())) for name, (_, bands) in zip(SENSORS, sensors)},
            nearest_offshore_lag_seconds_and_utc={name: bands[day]["nearest_water"]
                                                  for name, (_, bands) in zip(SENSORS, sensors)},
            same_day_offshore_rows_with_other_calendar_date_nearby=len(supported),
            same_day_offshore_rows_bracketed_by_different_dates=sum(bool(a and b) for a, b in supported),
        )
    report = dict(archives={name: pack[0] for name, pack in zip(SENSORS, sensors)},
                  nominal_footprints=dates, formal_scoring=False, row_locations_saved=False)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summary(parser.parse_args().output)
