"""Audit the Lynnhaven civil inlet public optical archive against Sentinel-1 IW RAW."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pyproj import CRS, Transformer
import requests
import shapefile
import shapely
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

CAM = "https://coastalimaging.erdc.dren.mil/Lynnhaven/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CENSUS = "https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/"
COHORT = ("2022-09-01T00:00:00.000Z", "2026-11-01T00:00:00.000Z")
INLET = "-76.092 36.908"
WATER_BOX = (-76.14, 36.88, -76.05, 36.95)
MAX_GAP_SECONDS = 180
IMAGE_DAYS = ("2023-10-01", "2023-08-26", "2024-06-21")


def receipt(response, body):
    return {
        "status": response.status_code, "bytes": len(body),
        "sha256": sha256(body).hexdigest(),
    }


def public_read(url, cap, params=None):
    for attempt in range(2):
        try:
            with requests.get(
                url, params=params, headers={"Accept-Encoding": "identity"}, stream=True,
                auth=lambda request: request, timeout=(7, 18),
            ) as response:
                response.raise_for_status()
                data = response.raw.read(cap + 1, decode_content=True)
                if len(data) > cap:
                    raise ValueError(f"Public read exceeded {cap} bytes for {url}")
                return data, receipt(response, data)
        except (requests.ConnectionError, requests.Timeout):
            if attempt:
                raise


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def read_catalogue():
    start, end = COHORT
    where = (
        "Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW__') and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({INLET})') and "
        f"ContentDate/Start ge {start} and ContentDate/Start lt {end}"
    )
    body, proof = public_read(CDSE, 240_000, {
        "$select": "Name,ContentDate,Id,Online,GeoFootprint", "$filter": where, "$top": 1000,
    })
    doc = json.loads(body)
    rows = doc["value"]
    assert "@odata.nextLink" not in doc and len(rows) == len({r["Name"] for r in rows})
    return rows, proof


def snap_key(day):
    folder = day.replace("-", "_")
    stamp = day.replace("-", "") + "T230000Z"
    return f"Processed/Orthophotos/cxgeo/{folder}/{stamp}.Lynnhaven.cxgeo.snap.tif"


def check_snap(day):
    key = snap_key(day)
    body, proof = public_read(CAM, 5_000, {
        "list-type": 2, "prefix": key, "max-keys": 5,
    })
    page = ET.fromstring(body)
    assert page.findtext("{*}IsTruncated") == "false"
    found = [row for row in page.findall("{*}Contents") if row.findtext("{*}Key") == key]
    assert len(found) <= 1
    return day, {
        "object_key": key, "listed": bool(found),
        "listed_bytes": int(found[0].findtext("{*}Size")) if found else 0, "query": proof,
    }


def potential_days(rows):
    by_day = {}
    for row in rows:
        interval = row["ContentDate"]
        t0, t1 = utc(interval["Start"]), utc(interval["End"])
        day = t0.date().isoformat()
        frame_time = t0.replace(hour=23, minute=0, second=0, microsecond=0)
        gap = max((t0 - frame_time).total_seconds(), (frame_time - t1).total_seconds(), 0)
        if gap <= MAX_GAP_SECONDS:
            by_day.setdefault(day, []).append((gap, row))
    return by_day


def county_water():
    all_water = []
    records = []
    for county in (51810, 51710):
        name = f"tl_2024_{county}_areawater"
        data, proof = public_read(CENSUS + name + ".zip", 1_000_000)
        with ZipFile(BytesIO(data)) as archive:
            assert archive.testzip() is None
            prj = archive.read(name + ".prj").decode()
            assert "NAD_1983" in prj or "North_American_1983" in prj
            with shapefile.Reader(shp=BytesIO(archive.read(name + ".shp"))) as reader:
                shapes = [shapely.make_valid(shape(item.__geo_interface__))
                          for item in reader.iterShapes(bbox=WATER_BOX)]
        clipped = unary_union(shapes).intersection(box(*WATER_BOX))
        all_water.append(clipped)
        records.append({"county_fips": county, "candidate_polygons": len(shapes), "request": proof})
    return unary_union(all_water), records


def orthophoto(day, raw, water, listing):
    data, proof = public_read(CAM + listing["object_key"], 1_600_000)
    assert len(data) == listing["listed_bytes"]
    with Image.open(BytesIO(data)) as img:
        img.load()
        assert img.mode == "RGB"
        pixels = np.asarray(img)
        tags = img.tag_v2
        epsg = next(tags[34735][index + 3] for index in range(4, len(tags[34735]), 4)
                    if tags[34735][index] == 3072)
        x_pitch, y_pitch, _ = tags[33550]
        col0, row0, _, x0, y0, _ = tags[33922]
        assert (row0, col0) == (0, 0)
    height, width = pixels.shape[:2]
    crs = CRS.from_epsg(epsg)
    axis_to_m = crs.axis_info[0].unit_conversion_factor
    metre2 = x_pitch * y_pitch * axis_to_m ** 2
    footprint = box(x0, y0 - height * y_pitch, x0 + width * x_pitch, y0)
    project_water = Transformer.from_crs(4269, crs, always_xy=True).transform
    project_radar = Transformer.from_crs(4326, crs, always_xy=True).transform
    common = transform(project_water, water).intersection(transform(project_radar, shape(raw["GeoFootprint"])))
    common = common.buffer(-20 / axis_to_m).intersection(footprint)
    x = x0 + x_pitch * (np.arange(width) + 0.5)
    y = y0 - y_pitch * (np.arange(height) + 0.5)
    nominal_water = shapely.contains_xy(common, x[None, :], y[:, None])
    nonblack = np.any(pixels != 0, axis=-1)
    return {
        "day": day, "path": listing["object_key"], "read": proof, "epsg": epsg,
        "dimensions_xy": [width, height], "pixel_dimensions_m": [x_pitch * axis_to_m, y_pitch * axis_to_m],
        "rectangle_km2": round(footprint.area * axis_to_m ** 2 / 1e6, 9),
        "nonblack_pixel_count": int(nonblack.sum()),
        "nonblack_census_inner_water_pixels_in_raw_catalogue_footprint": int((nonblack & nominal_water).sum()),
        "corresponding_km2": round(float((nonblack & nominal_water).sum() * metre2 / 1e6), 9),
    }


def probe_raw(product):
    name = product["Name"].removesuffix(".SAFE")
    body, proof = public_read(CMR, 65_000, {"provider": "ASF", "producer_granule_id": name})
    matches = [entry for entry in json.loads(body)["feed"]["entry"] if entry["title"] == name + "-RAW"]
    hosts = (".asf.alaska.edu",)
    links = sorted({link["href"] for entry in matches for link in entry.get("links", [])
                    if link.get("href", "").endswith("/" + name + ".zip")
                    and (urlparse(link["href"]).hostname or "").endswith(hosts)})
    endpoints = [f'{DOWNLOAD}({product["Id"]})/$value'] + links
    request_results = []
    for endpoint in endpoints:
        url = endpoint
        for _ in range(2):
            with requests.get(
                url, headers={"Range": "bytes=0-31"}, allow_redirects=False,
                stream=True, timeout=(7, 18), auth=lambda request: request,
            ) as response:
                payload = response.raw.read(32) if response.status_code == 206 else b""
                redirect = urljoin(url, response.headers["Location"]) if "Location" in response.headers else None
                request_results.append({
                    **receipt(response, payload), "host": urlparse(url).hostname,
                    "redirect_host": urlparse(redirect).hostname if redirect else None,
                    "content_range": response.headers.get("Content-Range"),
                })
                if not redirect or urlparse(redirect).hostname != "sentinel1.asf.alaska.edu":
                    break
                url = redirect
    return {"product": name, "asf_exact_metadata_rows": len(matches), "asf_query": proof, "bounded_access": request_results}


def main(destination):
    products, proof = read_catalogue()
    by_day = potential_days(products)
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = executor.submit(county_water)
        checks = dict(executor.map(check_snap, sorted(by_day)))
        water, water_proof = futures.result()
    matched = {day: sorted(rows, key=lambda item: (item[0], item[1]["Name"]))
               for day, rows in by_day.items() if checks[day]["listed"]}
    rows = [(day, row, checks[day]) for day in IMAGE_DAYS for _, row in matched[day][:1]]
    with ThreadPoolExecutor(max_workers=6) as executor:
        image_checks = [executor.submit(orthophoto, day, row, water, check) for day, row, check in rows]
        raw_checks = [executor.submit(probe_raw, row) for _, row, _ in rows]
        images = [item.result() for item in image_checks]
        raw = [item.result() for item in raw_checks]
    result = {
        "catalogue": {"cohort_utc": COHORT, "query": proof, "products": len(products)},
        "nominal_2300_candidate_dates": len(by_day),
        "nominal_2300_candidate_products": sum(map(len, by_day.values())),
        "actual_snapshot_dates": len(matched),
        "actual_snapshot_product_pairs": sum(map(len, matched.values())),
        "actual_snapshot_dates_by_year": dict(Counter(day[:4] for day in matched)),
        "closest_gap_seconds": min(gap for rows_for_day in matched.values() for gap, _ in rows_for_day),
        "pairs": {day: [{"gap_after_catalogue_end_seconds": gap,
                         "name": row["Name"], "clock_utc": row["ContentDate"]} for gap, row in days]
                  for day, days in sorted(matched.items())},
        "archive_index": checks,
        "water_polygon_sources": water_proof,
        "real_optical": images,
        "raw_access": raw,
        "native_raw_waveform_bytes_decoded": 0,
        "registered_snapshot_only": "Object-name clock, exact exposure and local radar timing are unverified.",
        "scored_water_km2": 0,
        "new_scored_captures": 0,
    }
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    main(parser.parse_args().output)
