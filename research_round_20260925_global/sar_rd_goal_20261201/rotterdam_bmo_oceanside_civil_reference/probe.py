#!/usr/bin/env python3
"""Independent civil camera/air survey admission for observed public SAR footprints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
import struct
from tempfile import TemporaryDirectory
from urllib.parse import quote
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import requests
from urllib3.util.retry import Retry
import shapely
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform

UM = "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/"
ROTTERDAM = "sar-data/tasks/Port of Rotterdam, Netherlands/"
LONG_BEACH = "sar-data/tasks/Port of Long Beach, California, United States/"
BMO_URL = "https://basisdata.nl/hwh-stereo/2025/Stereo/2025_beeldmiddenoverzicht_lrl.gpkg"
BMO_HASH = "4da8642c44eef1e681a9aeff548b6bb7b3828b3cdaa94762c256c82500f039ec"
BMO_LENGTH = 4239360
BMO_TABLE = '"2025_beeldmiddenoverzicht_lrl"'
SLIPS = "https://gis.oceansideca.org/gis/rest/services/TrakIT_GIS/TrakIT_viewer/MapServer/190/query"
NOAA = "https://www.fisheries.noaa.gov/inport/item/75459"
CAPELLA = ("https://capella-open-data.s3.us-west-2.amazonaws.com/stac/"
           "capella-open-data-by-datetime/capella-open-data-2026/capella-open-data-2026-11/")
CASES = (("09", "20261109232839_20261109232848"), ("12", "20261112222523_20261112222533"),
         ("15", "20261115212208_20261115212217"))


def read(url, *, params=None, limit=160_000, byte_range=None, allow_404=False):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        lo, n = byte_range
        headers["Range"] = f"bytes={lo}-{lo+n-1}"
        limit = n
    with requests.Session() as session:
        session.auth = lambda r: r
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=Retry(connect=1, read=1, total=1)))
        with session.get(url, params=params, headers=headers, stream=True,
                         timeout=(11, 18)) as response:
            if response.status_code == 404 and allow_404:
                return None, {"url": response.url, "status": 404, "bytes": 0}
            response.raise_for_status()
            b = response.raw.read(limit + 1, decode_content=True)
            receipt = {"url": response.url, "status": response.status_code,
                       "bytes": len(b), "sha256": sha256(b).hexdigest()}
            if len(b) > limit:
                raise ValueError("Response over the audited limit")
            if byte_range:
                content_range = response.headers.get("Content-Range", "")
                if (len(b) != n or response.status_code != 206
                        or not content_range.startswith(f"bytes {lo}-{lo + n - 1}/")):
                    raise ValueError("Server did not return the precise bounded range")
                receipt["range"] = content_range
            return b, receipt


def strptime_offset(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def ocean():
    params = {"where": "1=1", "outFields": "OBJECTID", "outSR": 4326, "geometryPrecision": 6,
              "resultRecordCount": 1000, "f": "geojson"}
    raw, rr = read(SLIPS, params=params, limit=300000)
    ctr, cr = read(SLIPS, params={"where": "1=1", "returnCountOnly": "true", "f": "json"})
    j = json.loads(raw)
    latlon = Transformer.from_crs(4326, 32611, always_xy=True).transform
    sl = [transform(latlon, shape(f["geometry"])) for f in j["features"] if f["geometry"]]
    if len(sl) != json.loads(ctr)["count"] or j.get("exceededTransferLimit"):
        raise ValueError("Official city slip inventory did not return all geometries")
    result = []
    for day, times in CASES:
        stem = "CAPELLA_C13_SM_CPHD_HH_" + times
        b, receipt = read(f"{CAPELLA}capella-open-data-2026-11-{day}/{stem}/{stem}.json")
        stac = json.loads(b)
        f = transform(latlon, shape(stac["geometry"]))
        header, raw_check = read(stac["assets"]["HH"]["href"], byte_range=(0, 1024))
        if not header.startswith(b"CPHD/"):
            raise ValueError("Public Capella byte range lacks a CPHD header")
        result.append({"item": receipt, "verified_cphd_header_range": raw_check,
                       "source_epoch": stac["properties"]["start_datetime"],
                       "municipal_slip_intersections": sum(f.intersects(g) for g in sl),
                       "nearest_municipal_slip_m": round(min(f.distance(g) for g in sl), 2)})
    return {"slip_count_endpoint": cr, "slip_full_geometry_response": rr, "slips": len(sl),
            "cases": result,
            "camera_owner": "https://americasboatingcluboceanside.org/webcam/",
            "camera_seeking_scope": "civil harbor camera cannot provide controls for these footprints"}


def source_umbra(prefix, pool):
    inventory_routes = []
    by_folder = {}
    params = {"list-type": 2, "prefix": prefix, "max-keys": 1000}
    for _ in range(4):
        b, receipt = read(UM, params=params, limit=700000)
        inventory_routes.append(receipt)
        doc = ET.fromstring(b)
        for entry in doc.findall("{*}Contents/{*}Key"):
            key = entry.text
            parts = key.removeprefix(prefix).split("/")
            if len(parts) == 3 and parts[0] and parts[1]:
                by_folder.setdefault((parts[0], parts[1]), []).append(key)
        if doc.findtext("{*}IsTruncated") == "false":
            break
        params["continuation-token"] = doc.findtext("{*}NextContinuationToken")
    else:
        raise ValueError("Public inventory exceeded the four-page declared ceiling")

    sidecars = [key for keys in by_folder.values() for key in keys if key.endswith(".stac.v2.json")]
    missing = sum(not any(key.endswith(".stac.v2.json") for key in keys)
                  for keys in by_folder.values())

    def get_item(key):
        raw, ref = read(UM + quote(key, safe="/"))
        return json.loads(raw), ref

    known = list(pool.map(get_item, sidecars))
    actual_raw = {key: [k for k in values if k.endswith(".cphd")] for key, values in by_folder.items()}
    receipt = {"folder_listing": inventory_routes,
               "phase_history_objects_listed": sum(len(v) for v in actual_raw.values()),
               "phase_history_public_keys": [key for values in actual_raw.values() for key in values],
               "folder_count": len({key[0] for key in by_folder}),
               "product_folders": len(by_folder), "sidecars_read": len(known),
               "standard_sidecars_not_found": missing,
               "read_receipts": [r for _, r in known]}
    return known, receipt


def fixed_marker_geography(known, point, epsg):
    to = Transformer.from_crs(4326, epsg, always_xy=True).transform
    monument = transform(to, Point(*point))
    matches = sorted((transform(to, shape(item["geometry"])).distance(monument), rr["url"])
                     for item, rr in known)
    return {"count_covering_permanent_moored_ship_marker": sum(x[0] == 0 for x in matches),
            "nearest_m": round(matches[0][0], 3), "nearest_source": matches[0][1]}


def read_bmo(path):
    rr = {"source": BMO_URL, "range": f"bytes 0-{BMO_LENGTH-1}/{BMO_LENGTH}"}
    if path:
        b = path.read_bytes()
        rr.update({"status": 206, "bytes": len(b), "sha256": sha256(b).hexdigest(),
                   "input_mode": "already anonymously obtained official range"})
    else:
        b, rr = read(BMO_URL, byte_range=(0, BMO_LENGTH))
    if sha256(b).hexdigest() != BMO_HASH:
        raise ValueError("Official exposure metadata differs from the checked archive version")
    with TemporaryDirectory(prefix="civil_bmo_2025_") as folder:
        p = Path(folder) / "coastal_scope.gpkg"
        p.write_bytes(b)
        with closing(sqlite3.connect(p.as_uri() + "?immutable=1&mode=ro", uri=True)) as db:
            rows = db.execute(f"SELECT opnamedatum,opnametijdstip,geom,gsd FROM {BMO_TABLE}").fetchall()
            srs = db.execute("SELECT srs_id FROM gpkg_geometry_columns").fetchone()[0]
    if srs != 28992:
        raise ValueError("Source exposure points no longer match Dutch RD New")
    dates = {}
    empty = 0
    for day, value, binary, gsd in rows:
        if not all((day, value, binary, gsd)):
            empty += 1
            continue
        if binary[:4] != b"GP\x00\x01" or len(binary) != 29:
            raise ValueError("Expected little-endian GeoPackage header with simple WKB point")
        x, y = struct.unpack_from("<dd", binary, 13)
        dt = datetime.fromisoformat(day + "T" + value)
        dates.setdefault(day, []).append((dt, x, y))
    return dates, {"file": rr, "features": len(rows), "missing_date_time_geometry_or_gsd": empty,
                   "crs": srs, "exposure_dates": len(dates), "first_date": min(dates),
                   "last_date": max(dates), "geometry": "camera/exposure centers (points)"}


def join_flights(known, dates):
    tol = 60
    time_zones = {"if_utc": timezone.utc, "if_amsterdam_civil_time": ZoneInfo("Europe/Amsterdam")}
    convert = Transformer.from_crs(4326, 28992, always_xy=True).transform
    marks = []
    for item, r in known:
        parent = transform(convert, shape(item["geometry"]))
        window = strptime_offset(item["properties"]["datetime"])
        epoch_days = {window.astimezone(tz).date().isoformat() for tz in time_zones.values()}
        rows = [row for day in epoch_days for row in dates.get(day, [])]
        if not rows:
            continue
        x, y = zip(*[(row[1], row[2]) for row in rows])
        distances = shapely.distance(parent, shapely.points(x, y))
        admissible = [i for i in range(len(rows)) if distances[i] <= 10000]
        nearby = {str(radius): sum(distances[i] <= radius for i in admissible)
                  for radius in (0, 2000, 5000, 10000)}
        results = {}
        for tag, tz in time_zones.items():
            diff = [(abs((rows[i][0].replace(tzinfo=tz) - window).total_seconds()), i)
                    for i in admissible]
            results[tag] = {"within_60s_in_10km": sum(t <= tol for t, _ in diff),
                            "minimum_time_offset_seconds_in_10km":
                                min((t for t, _ in diff), default=None)}
        marks.append({"radar_center_utc": window.isoformat(), "radar_sidecar": r["url"],
                      "date_anywhere_in_bmo": len(rows), "exposure_centers_by_margin_m": nearby,
                      "timing_assumptions": results})
    return {"comparison_radius_m": [0, 2000, 5000, 10000], "comparison_time_s": tol,
            "same_calendar_date_radar_products": len(marks), "same_day_support": marks,
            "products_with_exposure_center_in_10km": sum(
                mark["exposure_centers_by_margin_m"]["10000"] > 0 for mark in marks)}


def noaa_candidate(known):
    date = "2025-02-01"
    explicit = ("https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/"
                "2619f454-5271-4a4a-ad15-a79d301e88f4/2025-02-02-17-10-12_UMBRA-05/"
                "2025-02-02-17-10-12_UMBRA-05.stac.v2.json")
    raw, published = read(explicit)
    supplemental = json.loads(raw)
    selected = known + [(supplemental, published)]

    for item, response in selected:
        if "2025-02-02-17-10-12" not in str(item.get("id")) and (
                "2025-02-02-17-10-12" not in response["url"]):
            continue
        image_bounds = (-118.34, 33.66, -118.02, 33.8)
        from shapely.geometry import box
        geo = transform(Transformer.from_crs(4326, 32611, always_xy=True).transform,
                        shape(item["geometry"]))
        aerial = transform(Transformer.from_crs(4326, 32611, always_xy=True).transform,
                           box(*image_bounds))
        return {"noaa": NOAA, "noaa_date_only": date, "opened_radar_sidecar": response,
                "radar_center_utc": item["properties"]["datetime"],
                "fraction_nominal_radar_in_noaa_overall_bbox": round(geo.intersection(aerial).area / geo.area, 9),
                "radar_products_on_optical_utc_date": sum(
                    row["properties"]["datetime"].startswith(date) for row, _ in known)}
    return None


def native_positive_control(known, public_cphd_keys):
    checks = []
    for key in public_cphd_keys:
        asset = UM + quote(key, safe="/")
        folder = asset.rsplit("/", 1)[0]
        item, capture = next((item, r) for item, r in known
                             if r["url"].rsplit("/", 1)[0] == folder)
        b, r = read(asset, byte_range=(0, 1024))
        if b[:5] != b"CPHD/":
            raise ValueError("Range response is not a native phase-history file")
        header = b.split(b"\x0c", 1)[0].decode("ascii")
        offsets = {k: int(v) for k, v in re.findall(r"^([A-Z_]+) := (\d+)$", header, re.M)}
        raw, xr = read(asset, byte_range=(offsets["XML_BLOCK_BYTE_OFFSET"], offsets["XML_BLOCK_SIZE"]))
        xml = ET.fromstring(raw)
        fmt = xml.findtext("{*}Data/{*}SignalArrayFormat")
        widths = {"CI2": (2, ">bb"), "CI4": (4, ">hh"), "CF8": (8, ">ff")}
        width, pair_fmt = widths[fmt]
        samples = 128
        channel = xml.find("{*}Data/{*}Channel")
        sample_count = int(channel.findtext("{*}NumSamples"))
        vector_count = int(channel.findtext("{*}NumVectors"))
        index = (vector_count // 2) * sample_count + sample_count // 2 - samples // 2
        buf, sr = read(asset, byte_range=(offsets["SIGNAL_BLOCK_BYTE_OFFSET"] +
                                         int(channel.findtext("{*}SignalArrayByteOffset")) +
                                         index * width, samples * width))
        pairs = list(struct.iter_unpack(pair_fmt, buf))
        finite = sum(all(isfinite(x) for x in pair) for pair in pairs)
        nonzero = sum(all(isfinite(x) for x in pair) and any(x != 0 for x in pair) for pair in pairs)
        checks.append({"radar_sidecar": capture["url"], "signal_format": fmt, "header": r,
                       "radar_center_utc": item["properties"]["datetime"],
                       "xml": xr, "sampled_phase_pairs": samples, "finite_phase_pairs": finite,
                       "nonzero_phase_pairs": nonzero, "signal": sr})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-bmo", type=Path, help="Optional original verified official file")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=10) as pool:
        coast = pool.submit(ocean)
        rotterdam, rr = source_umbra(ROTTERDAM, pool)
        long_beach, lr = source_umbra(LONG_BEACH, pool)
        months, flight = read_bmo(args.existing_bmo)
        joined = join_flights(rotterdam, months)
        noaa = noaa_candidate(long_beach)
        result = {"oceanside": coast.result(), "rotterdam_source_inventory": rr,
                  "long_beach_source_inventory": lr, "dutch_airborne_exposure_metadata": flight,
                  "rotterdam_optical_competence": joined,
                  "rotterdam_native_bytes_control": native_positive_control(rotterdam, rr["phase_history_public_keys"]),
                  "rotterdam_stationary_marker": fixed_marker_geography(rotterdam, (4.471342, 51.904617), 32631),
                  "long_beach_stationary_marker": fixed_marker_geography(long_beach, (-118.18979, 33.7528), 32611),
                  "long_beach_noaa_adjacent_mosaic": noaa}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()





