"""Audit catalogued civil fixed objects against ordinary scanned-water cells."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from openpyxl import load_workbook
from pyproj import Transformer
import requests
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
DAY = date(2024, 10, 26)
TIME = "2024-10-26T05:05:41Z/2024-10-26T05:11:42Z"
DEA = ("https://ens.dk/media/8748/download", "https://ens.dk/media/8746/download")
SWEDISH_WIND = "https://services-eu1.arcgis.com/tvzS3dCZm1Mj9sOz/ArcGIS/rest/services/Vindkraftverk/FeatureServer/0/query"
DMI = "https://opendataapi.dmi.dk/v2/oceanObs/collections/"
SMHI = "https://opendata-download-ocobs.smhi.se/api/version/1.0/parameter/1.json"
BBOX = "15.12,55.20,16.20,55.78"
TO_LOCAL = Transformer.from_crs(6933, 25833, always_xy=True)
WGS_TO_LOCAL = Transformer.from_crs(4326, 25833, always_xy=True)
TO_WGS_UTM = {zone: Transformer.from_crs(zone, 4326, always_xy=True) for zone in (25832, 25833)}


def fetch(url, cap, params=None):
    with requests.get(url, params=params, stream=True, timeout=(8, 16),
                      auth=lambda request: request) as response:
        response.raise_for_status()
        body = response.raw.read(cap + 1, decode_content=True)
        if len(body) > cap:
            raise ValueError(f"Bound exceeded for {url}")
        return body, {"url": response.request.url, "status": response.status_code,
                      "bytes": len(body), "sha256": sha256(body).hexdigest()}


def geometry(geometry_path, groups_path):
    plan_raw, groups_raw = geometry_path.read_bytes(), groups_path.read_bytes()
    plan, rows = json.loads(plan_raw), json.loads(groups_raw)
    assert plan["geometry_crs"] == "EPSG:6933" and plan["cell_size_m"] == 250
    assert set(rows) == {tile["key"] for tile in plan["lattice_tiles"]}
    groups = {1: set(), 4: set()}
    declared_union = set()
    for tile in plan["lattice_tiles"]:
        registered = rows[tile["key"]]
        origin_x, origin_y = 16 * tile["grid_x"], 16 * tile["grid_y"]
        declared_union.update((origin_x + x, origin_y + y) for x, y in tile["local_cells"])
        for group in groups:
            groups[group].update((origin_x + x, origin_y + y) for x, y in registered[str(group)])
    groups["union"] = groups[1] | groups[4]
    assert groups["union"] == declared_union
    footprints = {}
    for name, cells in groups.items():
        polygons = [box(250 * x, 250 * y, 250 * (x + 1), 250 * (y + 1)) for x, y in cells]
        footprints[name] = transform(TO_LOCAL.transform, unary_union(polygons))
    assert [len(groups[key]) for key in (1, 4, "union")] == [3310, 6602, 9673]
    return footprints, {"geometry_sha256": sha256(plan_raw).hexdigest(),
                        "ordinary_group_masks_sha256": sha256(groups_raw).hexdigest(),
                        "cells": {str(key): len(cells) for key, cells in groups.items()},
                        "cell_membership_matches_declared_union": True}


def number(raw):
    return float(str(raw).replace(",", "."))


def day(raw):
    return date.fromisoformat(str(raw)[:10]) if raw not in (None, "", " ") else None


def alive(start, end):
    return start is not None and start <= DAY and (end is None or end > DAY)


def read_dea(url, historical):
    raw, evidence = fetch(url, 4_000_000)
    book = load_workbook(BytesIO(raw), read_only=True, data_only=True)
    sheet = book.active
    fields = next(sheet.iter_rows(min_row=3, max_row=3, max_col=16, values_only=True))
    positions = {item.strip(): i for i, item in enumerate(fields) if isinstance(item, str)}
    first = positions["Dato for oprindelig nettilslutning"]
    last = positions["Dato for afmeldning"]
    x, y = (positions[key] for key in ("UTM x-koordinat", "UTM y-koordinat"))
    location_columns = (positions["Kommune"], positions["Type af placering"])
    counter = Counter()
    points = []
    alternate_points = []
    for row in sheet.iter_rows(min_row=4, max_col=16, values_only=True):
        labels = [str(row[index]).strip() for index in location_columns]
        if "HAV" not in [label.upper() for label in labels]:
            continue
        counter["sea_rows"] += 1
        start, end = day(row[first]), day(row[last])
        if not alive(start, end):
            continue
        counter["active_on_date"] += 1
        if not row[x] or not row[y]:
            counter["missing_coordinates"] += 1
            continue
        tx, ty = number(row[x]), number(row[y])
        bornholm = any("bornholm" in label.casefold() or label.startswith("400 ") for label in labels)
        zone = 25833 if bornholm else 25832
        counter[f"zone_{zone}"] += 1
        points.append(Point(*WGS_TO_LOCAL.transform(*TO_WGS_UTM[zone].transform(tx, ty))))
        if not bornholm:
            alternate_points.append(Point(tx, ty))
    book.close()
    return {"source": evidence, "historical_file": historical, "classified": dict(counter)}, points, alternate_points


def spatial(points, footprints):
    result = {}
    for key, footprint in footprints.items():
        distances = sorted(footprint.distance(point) for point in points)
        result[str(key)] = {"rows": len(distances),
                            "contained": sum(d == 0 for d in distances),
                            "within_250_m": sum(d <= 250 for d in distances),
                            "within_500_m": sum(d <= 500 for d in distances),
                            "nearest_m": round(distances[0], 1) if distances else None}
    return result


def swedish_wind(footprints):
    params = {"f": "json", "inSR": 4326, "outSR": 4326, "geometryType": "esriGeometryEnvelope",
              "spatialRel": "esriSpatialRelIntersects", "geometry": BBOX, "where": "1=1",
              "outFields": "STATUS,UPPFORT,PLACERING", "resultRecordCount": 50}
    raw, evidence = fetch(SWEDISH_WIND, 30_000, params)
    response = json.loads(raw)
    assert not response.get("exceededTransferLimit")
    rows = response["features"]
    def date_qualified(row):
        attributes = row["attributes"]
        date_digits = "".join(value for value in str(attributes["UPPFORT"]) if value.isdigit())
        return attributes["STATUS"].strip().casefold().startswith("uppf") and (
            len(date_digits) == 8 and date_digits <= DAY.strftime("%Y%m%d")
        )
    qualified = [row for row in rows if date_qualified(row)]
    points = [Point(*WGS_TO_LOCAL.transform(row["geometry"]["x"], row["geometry"]["y"]))
              for row in qualified]
    return {"source": evidence, "bbox_rows": len(rows), "status_counts": Counter(
        row["attributes"]["STATUS"].strip() for row in rows), "commissioned_qualified": spatial(points, footprints)}


def stations(footprints):
    address = DMI + "station/items"
    raw, source = fetch(address, 450_000, {"limit": 400})
    decoded = json.loads(raw)
    dmi_pages = [source]
    dmi_rows = decoded["features"]
    following = [item["href"] for item in decoded["links"] if item["rel"] == "next"]
    if following:
        next_address, = following
        assert next_address.startswith(address + "?")
        raw, source = fetch(next_address, 450_000)
        decoded = json.loads(raw)
        assert not any(item["rel"] == "next" for item in decoded["links"])
        dmi_pages.append(source)
        dmi_rows += decoded["features"]
    dmi_pts = set()
    for row in dmi_rows:
        p = row["properties"]
        if alive(day(p.get("operationFrom")), day(p.get("operationTo"))):
            dmi_pts.add(tuple(row["geometry"]["coordinates"]))
    raw, dmi_obs_source = fetch(DMI + "observation/items", 200_000,
                                {"bbox": BBOX, "datetime": TIME, "limit": 40})
    obs = json.loads(raw)
    assert not any(item["rel"] == "next" for item in obs["links"])
    raw, smhi_source = fetch(SMHI, 90_000)
    station_rows = json.loads(raw)["station"]
    instant = datetime(2024, 10, 26, 5, 8, 42, tzinfo=timezone.utc).timestamp() * 1000
    sweden_points = [(item["longitude"], item["latitude"]) for item in station_rows
                     if not item["mobile"] and item["from"] <= instant <= item["to"]]
    def measure(points):
        return spatial([Point(*WGS_TO_LOCAL.transform(*point)) for point in points], footprints)
    return {"dmi_registry_source": dmi_pages, "dmi_station_records": len(dmi_rows),
            "dmi_active_positions": measure(dmi_pts), "dmi_observation_source": dmi_obs_source,
            "dmi_time_and_bbox_observations": len(obs["features"]),
            "smhi_wave_registry_source": smhi_source, "smhi_station_records": len(station_rows),
            "smhi_date_valid_nonmobile_stations": measure(sweden_points)}


def run(geometry_path, groups_path):
    footprints, geom = geometry(geometry_path, groups_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        current = pool.submit(read_dea, DEA[0], False)
        historical = pool.submit(read_dea, DEA[1], True)
        wind = pool.submit(swedish_wind, footprints)
        obs = pool.submit(stations, footprints)
        current_summary, current_points, current_alternative = current.result()
        hist_summary, hist_points, hist_alternative = historical.result()
        return {"scan_geometry": geom,
                "dea_registers": [current_summary, hist_summary],
                "dea_active_wind": spatial(current_points + hist_points, footprints),
                "dea_unregistered_zone33_stress_test": spatial(current_alternative + hist_alternative, footprints),
                "swedish_wind_search": wind.result(), "ocean_station_search": obs.result(),
                "newly_certified_false_alarm_area_km2": 0, "waveform_bytes_read": 0,
                "vessel_data_read": False, "new_detector_runs": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("public_geometry", type=Path)
    parser.add_argument("public_group_masks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.public_geometry, args.public_group_masks)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
