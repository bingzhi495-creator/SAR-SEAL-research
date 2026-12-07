"""Bounded anonymous check of public coastal reference timing and two historical GPS controls."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from PIL import Image
import requests
from bs4 import BeautifulSoup
from pyproj import Transformer
from shapely.geometry import Point, Polygon
from shapely.ops import transform, unary_union

TARGET = date(2026, 12, 6)
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
PANGAEA = "https://doi.pangaea.de/10.1594/PANGAEA."
BRS = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/"
DWD = "https://opendata.dwd.de/weather/webcam/Warnemuende-NW/"
PORT = "https://www.voydar.com/port/dewar-warnemunde"
CAMPAIGNS = "https://www.pangaea.de/expeditions/bybasis/Elisabeth%20Mann%20Borgese"
SEARCH = "https://www.pangaea.de/advanced/search.php"
PROJECT = Transformer.from_crs(4326, 25833, always_xy=True).transform
PORT_POINT = Point(12.096, 54.178)
PORT_METRIC = transform(PROJECT, PORT_POINT)
GPS_CONTROLS = (
    ("EMB404", "998863", "2026-11-11", "2026-11-17"),
    ("EMB405", "998861", "2026-10-27", "2026-11-10"),
)


def read(url, cap, params=None, method="GET"):
    for direct in (False, True):
        try:
            with requests.Session() as session:
                session.trust_env = not direct
                session.auth = lambda request: request
                with session.request(method, url, params=params, timeout=(4, 10), stream=True) as response:
                    if response.status_code in (407, 502, 503, 504):
                        continue
                    data = response.raw.read(cap + 1, decode_content=True) if method == "GET" else b""
                    if len(data) > cap:
                        raise ValueError("Response exceeded the byte limit")
                    return data, {
                        "source": url.split("?", 1)[0],
                        "http": response.status_code,
                        "bytes": len(data),
                        "sha256": sha256(data).hexdigest() if data else None,
                        "last_modified": response.headers.get("Last-Modified"),
                        "date": response.headers.get("Date"),
                        "content_length": response.headers.get("Content-Length"),
                        "cmr_hits": response.headers.get("CMR-Hits"),
                    }
        except requests.RequestException:
            continue
    raise RuntimeError(f"Public request failed for {urlsplit(url).hostname}")


def official_archive():
    days = [TARGET - timedelta(days=offset) for offset in (0, 1, 2, 3, 4, 5, 6, 8, 12)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        heads = list(pool.map(lambda d: read(BRS + f"aisdk-{d}.zip", 0, method="HEAD")[1], days))
    body, receipt = read("https://api.aistrail.com/v1/sources", 24_000)
    source_blob = json.loads(body)
    sources = next(value for value in source_blob.values() if isinstance(value, list))
    dma = next(source for source in sources if source["id"] == "dma")
    return {
        "day_object_heads": {str(day): head for day, head in zip(days, heads)},
        "third_party_repackaged_same_archive_last_date": dma["coverage"]["last_date"],
        "third_party_repackaged_available_until": dma["available_until"],
        "third_party_registry": receipt,
    }


def public_ports():
    body, receipt = read(PORT, 700_000)
    current, departed = BeautifulSoup(body, "html.parser").select("table")[:2]
    def rows(table):
        return [
            [column.get_text(" ", strip=True) for column in row.find_all("td")]
            for row in table.select("tr") if row.find("td")
        ]

    def utc(s):
        return datetime.strptime(s, "%b %d, %Y, %H:%M UTC").replace(tzinfo=timezone.utc)

    target = datetime.fromisoformat("2026-12-06T16:52:22.503068+00:00")
    durations = {"d": 86400, "h": 3600, "min": 60}
    closed = []
    for _, stop_label, resolution in rows(departed):
        tokens = re.findall(r"(\d+)\s*(d|h|min)\b", resolution)
        span = sum(int(value) * durations[unit] for value, unit in tokens)
        if not span:
            continue
        stop = utc(stop_label)
        start = stop - timedelta(seconds=span)
        if start <= target <= stop:
            closed.append((start, stop))
    near_clip = [
        utc(start) for _, start in rows(current)
        if utc(start).date() <= target.date() and utc(start) <= target
    ]
    return {
        "public_port_board": receipt,
        "ais_derived_closed_displayed_intervals_crossing_target": len(closed),
        "ais_derived_open_on_board_with_start_before_target": len(near_clip),
        "closed_interval_times_are_displayed_minute_and_rounded_duration": True,
        "target_vessel_location_or_ferry_identity_confirmed": False,
    }


def dwd_camera():
    out = {}
    for nominal in ("1640", "1650", "1700"):
        body, receipt = read(DWD + "Warnemuende-NW_20261206_" + nominal + ".exif", 64_000)
        fields = dict(
            line.split(": ", 1) for line in body.decode("latin1").splitlines() if ": " in line
        )
        out[nominal] = {
            "receipt": receipt,
            "camera_datetime_original": fields.get("DateTimeOriginal"),
            "camera_subsec_original": fields.get("SubSecTimeOriginal"),
            "exposure_time": fields.get("ExposureTime"),
            "explicit_utc_offset_or_gps_timestamp": any(
                key in fields for key in ("OffsetTimeOriginal", "GPSTimeStamp", "GPSDateStamp")
            ),
        }
    image, receipt = read(DWD + "Warnemuende-NW_20261206_1650_1200.jpg", 260_000)
    with Image.open(BytesIO(image)) as decoded:
        decoded.load()
        receipt["dimensions"] = list(decoded.size)
    out["visual_nw_1650"] = receipt
    return out


def as_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=timezone.utc)


def historical_gps(control):
    code, identifier, start, stop = control
    table, table_receipt = read(PANGAEA + identifier, 200_000, {"format": "textfile"})
    lines = table.decode("utf8").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("Date/Time\t"))
    points = [
        (as_utc(row["Date/Time"]), transform(PROJECT, Point(float(row["Longitude"]),
                                                            float(row["Latitude"]))))
        for row in csv.DictReader(lines[header:], delimiter="\t")
    ]
    params = {
        "provider": "ASF", "point": f"{PORT_POINT.x},{PORT_POINT.y}", "page_size": 200,
        "granule_ur": "S1*_IW_RAW__0SDV_*-RAW", "options[granule_ur][pattern]": "true",
        "temporal": f"{start}T00:00:00Z,{stop}T00:00:00Z",
    }
    data, cmr_receipt = read(CMR, 100_000, params)
    entries = json.loads(data)["feed"]["entry"]
    if len(entries) != int(cmr_receipt["cmr_hits"]):
        raise ValueError("CMR catalogue truncation")
    summaries = []
    for entry in entries:
        a, b = (as_utc(entry[k]) for k in ("time_start", "time_end"))
        mid = a + (b - a) / 2
        boundary = []
        for group in entry.get("polygons", []):
            for ring in group:
                values = list(map(float, ring.split()))
                polygon = Polygon(zip(values[1::2], values[::2]))
                boundary.append(transform(PROJECT, polygon if polygon.is_valid else polygon.buffer(0)))
        if not boundary:
            raise ValueError("No ASF footprint polygon")
        footprint = unary_union(boundary)
        nearby = [(t, xy) for t, xy in points if abs((t - mid).total_seconds()) <= 900]
        summary = {
            "product": entry["title"], "mother_clock_utc": [a.isoformat(), b.isoformat()],
            "within_900s": len(nearby),
            "within_900s_inside_mother_footprint": sum(footprint.covers(xy) for t, xy in nearby),
            "minimum_port_distance_km_within_900s": min(
                (round(xy.distance(PORT_METRIC) / 1000, 4) for t, xy in nearby), default=None
            ),
            "exact_mother_clock_samples_in_port_3km": sum(
                a <= t <= b and xy.distance(PORT_METRIC) <= 3000 for t, xy in nearby
            ),
        }
        for label, subset in (("before", [(t, xy) for t, xy in nearby if t <= mid]),
                              ("after", [(t, xy) for t, xy in nearby if t >= mid])):
            if subset:
                when, xy = min(subset, key=lambda point: abs((point[0] - mid).total_seconds()))
                summary[label] = {"delta_s": round((when - mid).total_seconds(), 3),
                                  "port_km": round(xy.distance(PORT_METRIC) / 1000, 4),
                                  "inside_mother": footprint.covers(xy)}
        summaries.append(summary)
    return {"campaign": code, "gps_10_min_rows": len(points), "pangaea_table": table_receipt,
            "raw_catalog": cmr_receipt, "scenes": summaries}


def target_gps():
    body, catalog = read(CAMPAIGNS, 250_000)
    rows = BeautifulSoup(body, "html.parser").find_all("li")
    campaign = next(row for row in rows if "EMB407" in row.get_text(" ", strip=True))
    data, index = read(SEARCH, 16_000, {"q": "EMB407"})
    return {"campaign_catalog": catalog, "campaign_name": "EMB407 ShIPPeRS",
            "dates": ["2026-11-30", "2026-12-11"],
            "linked_data_on_campaign_row": len(campaign.select("a[href]")),
            "search_index": index, "published_search_results": len(json.loads(data)["results"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        archive = pool.submit(official_archive)
        port = pool.submit(public_ports)
        dwd = pool.submit(dwd_camera)
        pending = pool.submit(target_gps)
        controls = [pool.submit(historical_gps, control) for control in GPS_CONTROLS]
        result = {"official_archive": archive.result(), "port": port.result(),
                  "dwd": dwd.result(), "target_cruise": pending.result(),
                  "historical_cruises": [control.result() for control in controls],
                  "exact_target_vessels": 0, "formal_scored_water_area_km2": 0}
    with args.output.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
