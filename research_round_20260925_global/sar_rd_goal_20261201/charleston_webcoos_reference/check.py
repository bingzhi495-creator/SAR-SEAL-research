"""Audit public historical Charleston WebCOOS access and nominal Capella proximity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import cos, hypot, radians
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree

import requests
from shapely import make_valid
from shapely.geometry import Point, shape
from shapely.ops import nearest_points


CAMERA_PAGE = "https://webcoos.org/cameras/nwlon_charleston/"
STATION = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/8665530.json"
S3 = "https://s3.us-west-2.amazonaws.com/webcoos"
ASSET_PATH = "media/sources/webcoos/groups/noaa/assets/"
FRAME_PATH = "/feeds/raw-video-data/products/one-minute-stills/elements/"
DAY = "2024-09-06"
TARGET_PREFIX = ASSET_PATH + "nwlon_charleston" + FRAME_PATH + "2024/09/06/"
CONTROL = (S3 + "/" + ASSET_PATH + "currituck_hampton_inn" + FRAME_PATH +
           "2022/11/16/currituck_hampton_inn-2022-11-16-141239Z.jpg")
API = "https://app.webcoos.org/webcoos/api/v1"
RADAR_STAC = ("https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/"
              "capella-open-data-2024/capella-open-data-2024-09/capella-open-data-2024-09-06/")
IDS = {kind: f"CAPELLA_C10_SS_{kind}_HH_20240906142501_20240906142519" for kind in ("CPHD", "GEC")}
URLS = {kind: RADAR_STAC + name + "/" + name + ".json" for kind, name in IDS.items()}


def grab(url, params=None, limit=20_000, interval=None):
    exception = None
    for proxy in (True, False):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                session.auth = lambda req: req
                headers = {"Accept-Encoding": "identity"}
                if interval:
                    headers["Range"] = interval
                with session.get(url, params=params, headers=headers, allow_redirects=False,
                                 stream=True, timeout=(5, 8)) as response:
                    body = response.raw.read(limit + 1, decode_content=True)
                    proof = {"url": url, "status": response.status_code, "bytes": len(body),
                             "sha256": sha256(body).hexdigest(),
                             "content_type": response.headers.get("Content-Type"),
                             "content_range": response.headers.get("Content-Range"),
                             "redirect_host": urlparse(response.headers.get("Location", "")).hostname,
                             "at_cap": len(body) > limit}
                    return proof, body
        except requests.RequestException as exc:
            exception = exc
    return {"url": url, "transport_error": type(exception).__name__}, b""


def archive_prefix(prefix, maximum):
    params = {"list-type": "2", "prefix": prefix, "max-keys": maximum}
    proof, body = grab(S3, params)
    proof["query"] = params
    if body.startswith(b"<?xml") and not proof["at_cap"]:
        xml = ElementTree.fromstring(body)
        proof.update(s3_error=xml.findtext("Code"), listed_count=xml.findtext("{*}KeyCount"),
                     is_truncated=xml.findtext("{*}IsTruncated"))
    return proof


def camera_elements():
    params = {"starting_after": DAY + "T14:22:00Z", "starting_before": DAY + "T14:28:00Z",
              "service": "nwlon_charleston-one-minute-stills-s3", "page_size": 15}
    proof, _ = grab(API + "/elements/", params)
    return proof | {"query": params}


def proximity(cphd, gec, station):
    common = make_valid(shape(cphd["geometry"])).intersection(make_valid(shape(gec["geometry"])))
    sensor, = station["stations"]
    point = Point(float(sensor["lng"]), float(sensor["lat"]))
    edge = nearest_points(point, common)[1]
    distance = hypot((point.x - edge.x) * 111.2 * cos(radians(point.y)), (point.y - edge.y) * 111.2)
    return {"station_id": sensor["id"], "gauge_point_inside_nominal_common": common.covers(point),
            "distance_to_nominal_common_approx_km": round(distance, 6), "camera_actual_fov_known": False}


def run():
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {kind: pool.submit(grab, url) for kind, url in (URLS | {"station": STATION}).items()}
        services = {
            "historical_day_prefix": pool.submit(archive_prefix, TARGET_PREFIX, 100),
            "historical_near_minute_prefix": pool.submit(archive_prefix, TARGET_PREFIX + "nwlon_charleston-" + DAY + "-142", 30),
            "historical_elements": pool.submit(camera_elements),
            "exact_camera_metadata": pool.submit(grab, API + "/assets/nwlon_charleston/"),
            "exact_camera_latest": pool.submit(grab, API + "/assets/nwlon_charleston/elements/latest/image/"),
            "camera_public_page": pool.submit(grab, CAMERA_PAGE),
            "public_128b_jpeg_control": pool.submit(grab, CONTROL, interval="bytes=0-127", limit=256),
        }
        docs = {k: f.result() for k, f in jobs.items()}
        results = {k: f.result() for k, f in services.items()}
    queries = {k: v[0] if isinstance(v, tuple) else v for k, v in results.items()}
    control = results["public_128b_jpeg_control"]
    queries["public_128b_jpeg_control"]["jpeg_signature"] = control[1].startswith(b"\xff\xd8\xff")
    area = None
    if all(p.get("status") == 200 and not p["at_cap"] for p, _ in docs.values()):
        area = proximity(*(json.loads(docs[k][1]) for k in ("CPHD", "GEC", "station")))
    return {"reference_center_utc": "2024-09-06T14:25:10.092262428Z",
            "reference_pulse_window_utc": ["2024-09-06T14:25:01.110229459Z", "2024-09-06T14:25:19.074133525Z"],
            "asset_responses": queries, "public_nominal_geometry_sources": {k: v[0] for k, v in docs.items()},
            "nominal_common_check": area, "target_camera_frame_obtained": False,
            "new_vessel_labels": 0, "new_certified_area_km2": 0.0, "raw_images_or_positions_saved": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
