"""Recheck ordinary RFInject inventory and independent Labrador source data.

Run: python -B verify.py PATH_TO_PUBLIC_CATALOG_CACHE --out receipt.json
Requires requests and shapely. Keeps only aggregate results and source receipts.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import transform, unary_union

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
RAW = "S1A_IW_RAW__0SDH_20220912T101317_20220912T101349_044970_055F55_1360"
SCIENTIFIC_CONCEPT = "G2449179392-ASF"
METADATA_CONCEPT = "G2449184352-ASF"
HF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0"
ZARR = "s1a-iw-raw-s-hv-20220912t101317-20220912t101349-044970-055f55.zarr"
NAV = "https://erddap.amundsenscience.com/erddap/tabledap/amundsen12447.csv"
WEATHER = "https://www.smartatlantic.ca/erddap/tabledap/"
TIDE = "https://api-iwls.dfo-mpo.gc.ca/api/v1/stations"
BOXES = {
    "British_Columbia_coastal_search": [-139, 47, -121, 56],
    "West_US_including_inland_buffer": [-131, 30, -116, 49],
    "Alaska_west_hemisphere": [-179.99, 48, -129.7, 73],
    "Hawaii": [-161, 18, -154, 23],
    "East_US": [-83, 34, -64, 49],
    "US_southeast_and_east_Gulf": [-93, 23, -74, 37],
    "US_west_Gulf": [-101, 26, -93, 30],
    "Puerto_Rico_and_US_Virgin_Islands": [-68.2, 17, -64.4, 19.5],
    "Atlantic_Canada": [-70, 42, -46, 64],
}


def fetch(url, params=None, *, cap=100_000, direct=False):
    with requests.Session() as session:
        session.trust_env = not direct
        with session.get(url, params=params, timeout=(12, 20), stream=True) as response:
            chunks = bytearray()
            for chunk in response.iter_content(8192):
                chunks.extend(chunk)
                if len(chunks) > cap:
                    raise RuntimeError(f"Response over byte cap: {url}")
            body = bytes(chunks)
            details = {
                "url": (response.history[0] if response.history else response).request.url,
                "status": response.status_code,
                "response_body_bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
            response.raise_for_status()
            return body, details


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def iso(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def series(endpoint, fields, start, end, *, direct=False):
    query = f"{fields}&time>={iso(start)}&time<={iso(end)}"
    body, details = fetch(endpoint + "?" + quote(query, safe="&,.=:"), direct=direct)
    header, units, *rows = csv.reader(io.StringIO(body.decode("utf-8")))
    if units[0] != "UTC":
        raise ValueError("Expected a UTC time column")
    return [dict(zip(header, row)) for row in rows if row], details


def inventory(directory):
    names = json.loads((directory / "names.json").read_text(encoding="utf-8-sig"))
    records = {}
    for index in range(15):
        records.update(json.loads((directory / f"cmr{index}.json").read_text(encoding="utf-8-sig")))
    polygons = {
        key: unary_union([Polygon(ring) for ring in value["points"]])
        for key, value in records.items()
    }
    cdse = json.loads((directory / "cdse_20250331T094256.json").read_text(encoding="utf-8-sig"))
    extra, = cdse["value"]
    polygons[extra["Name"].removesuffix(".SAFE")] = shape(extra["GeoFootprint"])
    product_keys = {tuple(name.split("_")[5:9]): name for name in polygons}
    asset_keys = {tuple(name.removesuffix(".zarr").upper().split("-")[5:9]) for name in names}
    if len(names) != len(polygons) or set(product_keys) != asset_keys:
        raise ValueError("Product and bucket snapshot keys disagree")
    return {
        "bucket": HF,
        "bucket_asset_count": len(names),
        "actual_cmr_footprints": len(records),
        "actual_cdse_footprints": 1,
        "snapshot_matches": {
            label: {
                "bounds_wgs84": bounds,
                "intersecting_products": [
                    key for key, polygon in sorted(polygons.items()) if polygon.intersects(box(*bounds))
                ],
            }
            for label, bounds in BOXES.items()
        },
    }


def inspect_parent():
    body, details = fetch(CMR, {"provider": "ASF", "producer_granule_id": RAW})
    by_id = {value["meta"]["concept-id"]: value["umm"] for value in json.loads(body)["items"]}
    raw = by_id[SCIENTIFIC_CONCEPT]
    if raw["GranuleUR"] != RAW + "-RAW" or by_id[METADATA_CONCEPT]["GranuleUR"] != RAW + "-METADATA_RAW":
        raise ValueError("CMR scientific and metadata granule identities disagree")
    geometry = raw["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    polygon = unary_union([
        Polygon([(v["Longitude"], v["Latitude"]) for v in g["Boundary"]["Points"]])
        for g in geometry
    ])
    timerange = raw["TemporalExtent"]["RangeDateTime"]
    return polygon, utc(timerange["BeginningDateTime"]), utc(timerange["EndingDateTime"]), details


def inspect_navigation(polygon, begin, end):
    half_window = timedelta(minutes=5)
    rows, details = series(NAV, "time,latitude,longitude", begin - half_window, end + half_window, direct=True)
    scale = 111.32 * math.cos(math.radians(polygon.centroid.y))

    def projection(x, y):
        return x * scale, y * 110.57

    planar_polygon = transform(projection, polygon)
    timed = [
        (utc(row["time"]), Point(float(row["longitude"]), float(row["latitude"])))
        for row in rows
    ]
    exact = [(now, p) for now, p in timed if begin <= now <= end]

    def aggregate(records):
        distances = [planar_polygon.distance(transform(projection, point)) for _, point in records]
        return {
            "samples": len(records),
            "distinct_timestamps": len({now for now, _ in records}),
            "inside_parent": sum(polygon.covers(point) for _, point in records),
            "closest_to_parent_km_local_planar_estimate": round(min(distances), 3) if distances else None,
            "maximum_sample_gap_s": max(
                ((b[0] - a[0]).total_seconds() for a, b in zip(records, records[1:])),
                default=None,
            ),
        }

    return {
        "doi": "https://doi.org/10.5884/12447",
        "instrument_metadata": "https://erddap.amundsenscience.com/erddap/info/amundsen12447/index.html",
        "exact_cmr_parent_window": aggregate(exact),
        "five_minute_expansion_at_each_end": aggregate(timed),
        "receipt": details,
    }


def inspect_weather(polygon, begin, end):
    hour = timedelta(hours=1)
    stations = {
        "Rigolet": "sma_negl_rigolet_nlqu0002",
        "North West River": "sma_negl_north_west_river_nlqu0007",
        "Black Tickle": "sma_negl_black_tickle_nlqu0003",
    }
    result = {}
    for station, dataset in stations.items():
        fields = "time,latitude,longitude,wind_spd_avg,wind_dir_avg,air_temp_avg"
        rows, details = series(WEATHER + dataset + ".csv", fields, begin - hour, end + hour)
        stamped = [(utc(row["time"]), row) for row in rows]
        closest, row = min(stamped, key=lambda v: max(begin - v[0], v[0] - end, timedelta()))
        point = Point(float(row["longitude"]), float(row["latitude"]))
        result[station] = {
            "samples": len(rows),
            "station_in_parent": polygon.covers(point),
            "closest_report_utc": iso(closest),
            "seconds_from_parent_start": int((closest - begin).total_seconds()),
            "seconds_from_parent_end": int((closest - end).total_seconds()),
            "reported_wind_m_s": float(row["wind_spd_avg"]),
            "reported_air_temperature_c": float(row["air_temp_avg"]),
            "receipt": details,
        }
    return result


def inspect_tide(begin, end):
    hour = timedelta(hours=1)
    result = {}
    for station_code in ("01280", "01267"):
        body, station_details = fetch(TIDE, {"code": station_code})
        station, = json.loads(body)
        body, data_details = fetch(TIDE + f"/{station['id']}/data", {
            "time-series-code": "wlo", "from": iso(begin - hour), "to": iso(end + hour),
        })
        result[station["officialName"]] = {
            "station_code": station_code,
            "metadata_receipt": station_details,
            "historical_observed_water_level_samples": len(json.loads(body)),
            "data_receipt": data_details,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog_cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    regional = inventory(args.catalog_cache)
    polygon, begin, end, source = inspect_parent()
    body, zarr_receipt = fetch(f"{HF}/resolve/{ZARR}/burst_0/echo/zarr.json")
    array = json.loads(body)
    result = {
        "scene": {
            "producer_id": RAW,
            "scientific_granule": SCIENTIFIC_CONCEPT,
            "metadata_sibling": METADATA_CONCEPT,
            "begin_utc": iso(begin), "end_utc": iso(end),
            "receipt": source,
            "esa_polarization": "HV",
            "first_burst_echo_metadata": {
                "shape": array["shape"], "data_type": array["data_type"],
                "receipt": zarr_receipt,
                "iq_values_read": 0,
            },
        },
        "regional_snapshot": regional,
        "independent_survey_navigation": inspect_navigation(polygon, begin, end),
        "fixed_weather": inspect_weather(polygon, begin, end),
        "historical_tide": inspect_tide(begin, end),
        "reference_scope": "survey-vessel negative coverage and fixed-station environmental context only",
        "vessel_truth_points_admitted": 0,
        "prediction_or_engineering_score_computed": False,
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
