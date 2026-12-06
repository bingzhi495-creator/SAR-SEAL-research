"""Check civilian Canadian aerial-photo catalogues against two public RFInject mothers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from pyproj import Geod
import requests
from shapely.geometry import Polygon, shape
from shapely.ops import nearest_points

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
EODMS = "https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections"
HF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve"
PRODUCTS = (
    ("S1A_IW_RAW__0SDH_20220912T101317_20220912T101349_044970_055F55_1360",
     "s1a-iw-raw-s-hv-20220912t101317-20220912t101349-044970-055f55.zarr"),
    ("S1A_IW_RAW__0SDV_20250315T214840_20250315T214912_058321_0735B4_4BEE",
     "s1a-iw-raw-s-vh-20250315t214840-20250315t214912-058321-0735b4.zarr"),
)
CONTROL_ID = "6014ad95-c37a-401e-852b-82b8e4b7686c"
COLLECTIONS = ("NAPL", "SGBAirPhotos")


def request(url, max_bytes, params=None, byte_range=None, read_error=True, follow_redirects=False):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    with requests.get(
        url, params=params, headers=headers, stream=True, timeout=(8, 18),
        allow_redirects=follow_redirects, auth=lambda req: req,
    ) as response:
        if read_error:
            response.raise_for_status()
        body = (
            response.raw.read(max_bytes + 1, decode_content=True)
            if response.status_code in (200, 206) else b""
        )
        assert len(body) <= max_bytes, f"Exceeded {max_bytes} bytes for {url}"
        return body, {
            "http": response.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest(),
            "content_range": response.headers.get("Content-Range"),
        }


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def output_utc(time):
    return time.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def mother(product):
    name, bucket = product
    body, proof = request(CMR, 18_000, {"provider": "ASF", "producer_granule_id": name})
    result, = [row for row in json.loads(body)["feed"]["entry"] if row["title"] == name + "-RAW"]
    coords = list(map(float, result["polygons"][0][0].split()))
    polygon = Polygon(zip(coords[1::2], coords[::2]))
    assert polygon.is_valid
    dimensions, payload_proof = request(f"{HF}/{bucket}/burst_0/echo/zarr.json", 4096, follow_redirects=True)
    array = json.loads(dimensions)
    assert array["data_type"] == "complex64"
    return polygon, utc(result["time_start"]), utc(result["time_end"]), {
        "raw_parent": name, "footprint_bbox_wsen": list(polygon.bounds), "cmr_receipt": proof,
        "rfinject_configuration": {"receipt": payload_proof, "group": 0, "shape": array["shape"]},
    }


def search(collection, extent, interval, limit=5):
    body, proof = request(
        f"{EODMS}/{collection}/items", 55_000,
        {"bbox": ",".join(map(str, extent)), "datetime": "/".join(interval), "limit": limit},
    )
    data = json.loads(body)
    features = data["features"]
    assert data["numberReturned"] == len(features)
    return features, {
        "collection": collection, "requested_utc": interval, "bbox_wsen": extent,
        "items_returned": len(features), "next_page": any(x["rel"] == "next" for x in data["links"]),
        "query": proof,
    }


def time_screen(collection, polygon, t0, t1):
    slack = timedelta(seconds=180)
    first, last = t0 - slack, t1 + slack
    midnight = first.replace(hour=0, minute=0, second=0, microsecond=0)
    day_end = last.replace(hour=23, minute=59, second=59, microsecond=999000)
    windows = {
        "raw_directory_interval_padded_180s": (output_utc(first), output_utc(last)),
        "whole_touched_utc_days": (output_utc(midnight), output_utc(day_end)),
    }
    result = {}
    for kind, window in windows.items():
        photos, proof = search(collection, polygon.bounds, window)
        assert not proof["next_page"]
        result[kind] = {
            **proof,
            "positive_area_overlap": sum(polygon.intersection(shape(row["geometry"])).area > 0 for row in photos),
        }
    return result


def control(polygons):
    body, proof = request(f"{EODMS}/SGBAirPhotos/items/{CONTROL_ID}", 18_000)
    data = json.loads(body)
    props = data["properties"]
    assert props["area"] == "SaintAugustin" and props["gsd"] == 0.15
    footprint = shape(data["geometry"])
    geodesic = Geod(ellps="WGS84")
    positions = []
    for polygon in polygons:
        p, q = nearest_points(polygon, footprint)
        _, _, distance = geodesic.inv(p.x, p.y, q.x, q.y)
        positions.append({
            "positive_area_overlap": footprint.intersection(polygon).area > 0,
            "approx_nearest_planar_lonlat_points_distance_km": round(distance / 1000, 3),
        })
    paths = {key: data["assets"][key]["href"] for key in ("product", "thumbnail")}
    assert all(urlsplit(url).hostname == "eodms-sgdot.nrcan-rncan.gc.ca" for url in paths.values())
    payload, thumbnail = request(paths["thumbnail"], 16_384, byte_range="bytes=0-16383")
    assert thumbnail["http"] == 206 and payload.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(BytesIO(payload)) as image:
        size = image.size
    _, archive = request(paths["product"], 32, byte_range="bytes=0-31", read_error=False)
    return {
        "canonical_public_feature_id": CONTROL_ID, "acquisition_utc": props["datetime"],
        "image_footprint_bbox_wsen": list(footprint.bounds), "nominal_gsd_metres": props["gsd"],
        "camera": props["camera_name"], "metadata": proof, "mother_overlap": positions,
        "thumbnail_header_bytes": thumbnail, "thumbnail_dimensions": size, "full_product_prefix": archive,
    }


def main(output):
    with ThreadPoolExecutor(max_workers=4) as executor:
        sources = list(executor.map(mother, PRODUCTS))
        photo_control = executor.submit(control, [item[0] for item in sources])
        all_jobs = {
            (i, series): executor.submit(time_screen, series, polygon, t0, t1)
            for i, (polygon, t0, t1, _) in enumerate(sources) for series in COLLECTIONS
        }
        broad, broad_receipt = search(
            "SGBAirPhotos", (-62.484, 51.2055, -57.1283, 54.6729),
            ("2008-01-01T00:00:00Z", "2025-12-31T23:59:59Z"), limit=3,
        )
        outcome = [
            {**row, "flight_index": {series: all_jobs[i, series].result() for series in COLLECTIONS}}
            for i, (_, _, _, row) in enumerate(sources)
        ]
        control_receipt = photo_control.result()
    legacy, old = request(f"{EODMS}/NAPL", 9000)
    regular, newer = request(f"{EODMS}/SGBAirPhotos", 9000)
    metadata = {}
    for collection, data, proof in (("NAPL", legacy, old), ("SGBAirPhotos", regular, newer)):
        metadata[collection] = {"published_temporal_extent": json.loads(data)["extent"]["temporal"],
                                "query": proof}
    result = {
        "collection_metadata": metadata,
        "rfinject_mothers": outcome,
        "broader_geographic_and_historical_count_control": {
            **broad_receipt, "first_three_timestamps": [row["properties"]["datetime"] for row in broad],
        },
        "historical_optical_read_control": control_receipt,
        "waveform_bytes_read": 0,
        "new_qualified_independent_capture_dates": 0,
        "new_scored_km2": 0,
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    main(parser.parse_args().output)
