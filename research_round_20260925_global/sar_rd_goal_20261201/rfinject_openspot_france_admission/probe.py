"""Screen published 1.5-metre OpenSpot imagery for contemporaneous RFInject coverage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image
import requests
from shapely import make_valid
from shapely.geometry import Polygon, box, shape


BASE = "https://openspot-dinamis.data-terra.org/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
REGION_BOXES = (box(-6.6, 42, 8.5, 51), box(7.7, 40.9, 10, 43.2))
YEARS = range(2019, 2026)


def read(url, limit, params=None, header_range=None):
    headers = {"Accept-Encoding": "identity"}
    if header_range:
        headers["Range"] = header_range
    with requests.get(
        url, params=params, headers=headers, stream=True, auth=lambda request: request,
        timeout=(8, 20),
    ) as response:
        response.raise_for_status()
        body = response.raw.read(limit + 1, decode_content=True)
        assert len(body) <= limit
        return body, {
            "status": response.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest(),
            "content_range": response.headers.get("Content-Range"),
        }


def radar_candidates(cache):
    body = cache.read_bytes()
    source = json.loads(body)
    assert len(source["queries"]) == source["complete_known_parent_count"] == 145
    rows = []
    for row in source["queries"]:
        bounds = parse_qs(urlsplit(row["receipt"]["url"]).query)["bbox"][0]
        area = box(*map(float, bounds.split(",")))
        if any(area.intersects(region) for region in REGION_BOXES):
            rows.append(row["source"].removesuffix(".SAFE"))
    return rows, sha256(body).hexdigest()


def mother(name):
    data, proof = read(CMR, 20_000, {"provider": "ASF", "producer_granule_id": name})
    candidates, = [row for row in json.loads(data)["feed"]["entry"] if row["title"] == name + "-RAW"]
    numbers = list(map(float, candidates["polygons"][0][0].split()))
    polygon = Polygon(zip(numbers[1::2], numbers[::2]))
    assert polygon.is_valid
    proof["start_utc"], proof["end_utc"] = candidates["time_start"], candidates["time_end"]
    return name, polygon, proof


def open_spot(year):
    data, proof = read(f"{BASE}api/geo/{year}_PAN", 180_000)
    catalogue = json.loads(data)
    assert catalogue["type"] == "FeatureCollection"
    assert not catalogue.get("links") and len(catalogue["features"]) > 0
    result = []
    for entry in catalogue["features"]:
        keys = entry["properties"]
        assert keys["mode_"] == "PAN" and keys["resolution"] == 1.5
        photo_day = date.fromisoformat(keys["img_date"])
        geo = make_valid(shape(entry["geometry"]))
        assert geo.area > 0
        result.append({
            "product": keys["ds_name"], "quicklook": keys["f_quicklook"],
            "date": photo_day, "geometry": geo,
        })
    count = len(result)
    assert count == len({row["product"] for row in result})
    return result, {
        "catalogue_year_label": year, "tiles": count,
        "first_actual_acquisition_day": min(row["date"] for row in result).isoformat(),
        "last_actual_acquisition_day": max(row["date"] for row in result).isoformat(),
        "response": proof,
    }


def compare(name, footprint, clocks, optical):
    first = datetime.fromisoformat(clocks["start_utc"].replace("Z", "+00:00")).date()
    last = datetime.fromisoformat(clocks["end_utc"].replace("Z", "+00:00")).date()

    def signed_days(row):
        day = row["date"]
        return (day - first).days if day < first else max((day - last).days, 0)

    date_matches = [row for row in optical if first <= row["date"] <= last]
    spatial_matches = [row for row in optical if row["geometry"].intersection(footprint).area > 0]
    nearest = min(spatial_matches, key=lambda row: (abs(signed_days(row)), row["product"]), default=None)
    return {
        "rfinject_cmr_mother": name,
        "cmr": clocks,
        "all_spatial_pairs": len(spatial_matches),
        "same_utc_year_spatial_pairs": sum(row["date"].year == first.year for row in spatial_matches),
        "nationwide_timestamp_day_rows": len(date_matches),
        "same_acquisition_day_spatial_pairs": sum(signed_days(row) == 0 for row in spatial_matches),
        "nearest_spatial_pair": {
            "image_date": nearest["date"].isoformat(), "signed_day_difference": signed_days(nearest),
            "public_product": nearest["product"], "provider_quicklook": nearest["quicklook"],
        } if nearest else None,
    }


def quicklook(control):
    path = control["nearest_spatial_pair"]["provider_quicklook"]
    payload, proof = read(f"{BASE}api/lien_jpg/{path}", 65_536, header_range="bytes=0-65535")
    assert proof["status"] == 206 and payload.startswith(b"\xff\xd8")
    with Image.open(BytesIO(payload)) as image:
        exif = image.getexif()
        has_acquisition_clock = any(
            tag in exif or tag in exif.get_ifd(34665) for tag in (306, 36867, 36868)
        )
        width, height = image.size
    return {
        "provider_quicklook": path, "optical_product": control["nearest_spatial_pair"]["public_product"],
        "acquisition_day": control["nearest_spatial_pair"]["image_date"],
        "image_dimensions": [width, height], "independent_exif_time": has_acquisition_clock,
        "bounded_archive_read": proof,
    }


def main(cohort, output):
    mothers, prior_digest = radar_candidates(cohort)
    with ThreadPoolExecutor(max_workers=8) as executor:
        source_jobs = [executor.submit(open_spot, year) for year in YEARS]
        scene_jobs = [executor.submit(mother, name) for name in mothers]
        catalogues = [future.result() for future in source_jobs]
        scenes = [future.result() for future in scene_jobs]
    optical = [row for rows, _ in catalogues for row in rows]
    assert len({row["product"] for row in optical}) == len(optical)
    pairs = [compare(name, shape, clocks, optical) for name, shape, clocks in scenes]
    control, = [row for row in pairs if row["rfinject_cmr_mother"].endswith("_CAB1")]
    output.write_text(json.dumps({
        "ordinary_145_mother_inventory_sha256": prior_digest,
        "france_and_corsica_conservative_bbox_candidates": len(mothers),
        "actual_open_spot_catalogues": [proof for _, proof in catalogues],
        "public_panchromatic_records": len(optical),
        "geometric_scene_and_tile_pairs": sum(row["all_spatial_pairs"] for row in pairs),
        "same_acquisition_day_and_geometry_pairs": sum(row["same_acquisition_day_spatial_pairs"] for row in pairs),
        "mothers": pairs,
        "channel_nearby_quicklook": quicklook(control),
        "paired_high_resolution_optical_pixels_read": 0,
        "waveform_bytes_read": 0,
        "new_scored_water_km2": 0,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=base.parent / "rfinject_full_optical_catalogue_join" / "earth_search.json")
    parser.add_argument("--output", type=Path, default=base / "receipt.json")
    args = parser.parse_args()
    main(args.cohort, args.output)
