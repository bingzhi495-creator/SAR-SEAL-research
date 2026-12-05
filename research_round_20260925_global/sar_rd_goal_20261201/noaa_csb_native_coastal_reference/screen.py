"""Screen NOAA/IHO public sounding tracks against RFInject SAR scene footprints.

Usage: python -B screen.py CACHE_DIRECTORY receipt.json
The cache contains only the already-verified public CMR/CDSE scene metadata and
Natural Earth ocean geometry. Requests query only counts, with no order created.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests
import shapely
from shapely.geometry import Polygon, box, shape
from shapely.geometry.polygon import orient

API = "https://gis.ngdc.noaa.gov/arcgis/rest/services/csb/MapServer/1/query"
CONTROL_DATE_START = datetime(2023, 1, 1, tzinfo=timezone.utc)
CONTROL_DATE_END = datetime(2023, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
MIN_WATER_KM2 = 800
WINDOW = timedelta(minutes=3)


def scene_geometry(cache):
    records = {}
    for i in range(15):
        records.update(json.loads((cache / f"cmr{i}.json").read_bytes()))
    parents = {
        name: shapely.make_valid(Polygon(max(row["points"], key=len)))
        for name, row in records.items()
    }
    supplement, = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
    parents[supplement["Name"].removesuffix(".SAFE")] = shapely.make_valid(shape(supplement["GeoFootprint"]))
    if len(parents) != 145:
        raise ValueError("Expected the verified 145-parent ordinary snapshot")
    ocean, = json.loads((cache / "ocean.json").read_bytes())["features"]
    ocean = shapely.make_valid(shape(ocean["geometry"])).simplify(.025, preserve_topology=True)
    ocean = shapely.make_valid(ocean)
    selected = {}
    for name, footprint in parents.items():
        approximate_ocean = footprint.intersection(ocean).area * 12364 * math.cos(math.radians(footprint.centroid.y))
        if approximate_ocean < MIN_WATER_KM2:
            continue
        a, b = name.split("_")[5:7]
        start, end = [datetime.strptime(v, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for v in (a, b)]
        selected[name] = (footprint, start, end, round(approximate_ocean, 3))
    return selected


def arcgis_polygon(footprint):
    polygons = [footprint] if footprint.geom_type == "Polygon" else list(shapely.get_parts(footprint))
    rings = []
    for part in polygons:
        if not isinstance(part, Polygon):
            raise ValueError("Expected polygonal scene footprint")
        polygon = orient(part, sign=-1.0)
        rings.extend([list(polygon.exterior.coords)] + [list(r.coords) for r in polygon.interiors])
    return json.dumps({"rings": rings, "spatialReference": {"wkid": 4326}}, separators=(",", ":"))


def count(footprint, begin, end):
    sqltime = "%Y-%m-%d %H:%M:%S"
    params = {
        "f": "json",
        "geometry": arcgis_polygon(footprint),
        "geometryType": "esriGeometryPolygon",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "returnCountOnly": "true",
        "returnGeometry": "false",
        "where": (
            f"START_DATE <= TIMESTAMP '{end.strftime(sqltime)}' "
            f"AND END_DATE >= TIMESTAMP '{begin.strftime(sqltime)}'"
        ),
    }
    for attempt in range(2):
        try:
            with requests.get(API, params=params, timeout=(7, 15), stream=True,
                              auth=lambda request: request, headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                body = response.raw.read(4097)
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
    if len(body) > 4096:
        raise ValueError("Expected a small count-only response")
    payload = json.loads(body)
    if type(payload.get("count")) is not int:
        raise ValueError("ArcGIS did not return a count")
    return {
        "count": payload["count"],
        "status": response.status_code,
        "bytes": len(body),
        "sha256": sha256(body).hexdigest(),
        "query_url": (response.history[0] if response.history else response).request.url,
    }


def inspect(item):
    name, (geometry, start, end, water) = item
    day = start.replace(hour=0, minute=0, second=0)
    scopes = {
        "parent_time": (start, end),
        "three_minutes_each_end": (start - WINDOW, end + WINDOW),
        "utc_day": (day, day + timedelta(days=1, seconds=-1)),
    }
    result = {"approximate_ocean_km2": water}
    for label, extent in scopes.items():
        try:
            result[label] = count(geometry, *extent)
        except (requests.RequestException, ValueError) as exc:
            result[label] = {"error": type(exc).__name__}
    return name, result


def inspect_same_year(name, geometry, start, end):
    year_begin = start.replace(month=1, day=1, hour=0, minute=0, second=0)
    year_end = year_begin.replace(year=start.year + 1) - timedelta(seconds=1)
    report = count(geometry, year_begin, year_end)
    if name.endswith("_C1E0") and report["count"] == 1:
        parts = urlsplit(report["query_url"])
        params = {key: value[0] for key, value in parse_qs(parts.query).items()}
        del params["returnCountOnly"]
        params.update(outFields="START_DATE,END_DATE", resultRecordCount="8")
        with requests.get(API, params=params, timeout=(7, 15), stream=True,
                          auth=lambda request: request,
                          headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            payload = response.raw.read(4097)
        if len(payload) > 4096:
            raise ValueError("Annual control should contain only two timestamp fields")
        row, = json.loads(payload)["features"]
        values = row["attributes"]
        first, last = [
            datetime.fromtimestamp(values[field] / 1000, timezone.utc)
            for field in ("START_DATE", "END_DATE")
        ]
        report["one_line_coverage_interval_utc"] = [first.isoformat(), last.isoformat()]
        report["seconds_from_radar_end_to_line_start"] = int((first - end).total_seconds())
        report["timing_only_receipt"] = {
            "url": (response.history[0] if response.history else response).request.url,
            "status": response.status_code, "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
        }
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_catalogue_cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cases = scene_geometry(args.public_catalogue_cache)
    controls = {
        "US_Gulf_of_Maine_2023": count(box(-71, 41.5, -69, 43.5), CONTROL_DATE_START, CONTROL_DATE_END),
        "Norway_coast_2023": count(box(5, 60, 6, 61), CONTROL_DATE_START, CONTROL_DATE_END),
    }
    if not all(row["count"] > 0 for row in controls.values()):
        raise ValueError("A geographic and temporal positive control produced no holdings")
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = dict(pool.map(inspect, sorted(cases.items())))
    annual_tags = {'2BCB', '6669', '44A7', 'C1E0', 'D3C7', '82C1', 'CAB1', 'E642', '8693'}
    annual = {name: inspect_same_year(name, geom, a, b)
              for name, (geom, a, b, _) in sorted(cases.items()) if name[-4:] in annual_tags}
    args.out.write_text(json.dumps({
        "catalogue_scope": "145 verified RFInject Sentinel-1 mother products",
        "min_approximate_nominal_ocean_km2": MIN_WATER_KM2,
        "scenes_selected": len(records),
        "count_definition": "public line geometry intersects RAW footprint, and line-level time interval overlaps",
        "positive_controls": controls,
        "same_footprint_and_acquisition_year_priority_cases": annual,
        "scenes": records,
        "soundings_individually_read": 0,
        "truth_points_admitted": 0,
        "detector_scored": False,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
