"""Check a public archived Lillevik frame and nominal overlap with the 2BCB raw acquisition."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
import re
import runpy
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from PIL import Image
import requests
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import transform, unary_union


BASE = Path(__file__).resolve().parent
CAMERA = "https://lilleviklofoten.no/webcam/"
FRAME = "20190610073009"
COMMON = BASE.parent / "norway_2bcb_aquaculture_raw_admission" / "probe.py"
CMR = "https://cmr.earthdata.nasa.gov/search/"
NODE_CONCEPT = "G3053869139-ASF"
CAMERA_CONCEPT = "G3053868896-ASF"
SITE = (14.091728, 68.330081)
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"
GEONAMES = "https://api.kartverket.no/stedsnavn/v1/navn"
LOCATIONS = (("Kvalnes", 381913), ("Middagstinden", 745093))


def read(client, url, cap, params=None):
    with client.get(url, params=params, stream=True, timeout=(8, 22), allow_redirects=False,
                    headers={"Accept-Encoding": "identity", "Accept": "application/json,*/*"}) as response:
        body = response.raw.read(cap + 1, decode_content=True)
        if response.status_code != 200 or len(body) > cap:
            raise RuntimeError(f"HTTP {response.status_code}, bytes {len(body)}, budget {cap}, {response.url}")
        return body, {"url": response.url, "status": response.status_code, "bytes": len(body),
                      "sha256": sha256(body).hexdigest()}


def utc(timecode):
    return datetime.fromisoformat(timecode.replace("Z", "+00:00"))


def local_point(lon, lat):
    return ((lon - SITE[0]) * 111.195 * cos(radians(SITE[1])), (lat - SITE[1]) * 111.195)


def local_polygon(poly):
    return transform(local_point, poly)


def inspect_frame(client):
    archive, archive_receipt = read(client, CAMERA, 110_000, {"type": "day", "date": FRAME[:8]})
    selected, selected_receipt = read(client, CAMERA, 50_000, {"type": "one", "image": FRAME})
    page = BeautifulSoup(selected, "html.parser")
    image_url = page.find("meta", property="og:image")["content"]
    if image_url != urljoin(CAMERA, "2019/06/10/20190610073009.jpg"):
        raise ValueError("The canonical image differs from the selected public frame")
    img_body, img_receipt = read(client, image_url, 80_000)
    with Image.open(BytesIO(img_body)) as image:
        image.load()
        exif = image.getexif()
        exif_dates = any(k in exif for k in (306, 36867, 36868)) or any(k in exif.get_ifd(34665) for k in (306, 36867, 36868, 36880, 36881, 36882))
        xmp = image.info.get("xmp", b"")
        capture_fields_xmp = bool(re.search(rb"(?:CreateDate|DateTimeOriginal|DateCreated|TimeZone|OffsetTime)", xmp, re.I))
        rights_fields_xmp = bool(re.search(rb"(?:rights|license|copyright)", xmp, re.I))
        size = list(image.size)
        encoding = image.format
    code = "https://raw.githubusercontent.com/cloveras/webcam/main/"
    config, config_receipt = read(client, code + "WebcamConfig.php", 12_000)
    script, script_receipt = read(client, code + "cron/rename_and_make_mini_images.sh", 12_000)
    if b"'Europe/Oslo'" not in config or b"Lillevik Lofoten_01_//" not in script:
        raise ValueError("Public clock or filename configuration no longer matches this receipt")
    files = sorted(set(re.findall(rb"20190610\d{6}", archive)))
    times = [datetime.strptime(x.decode(), "%Y%m%d%H%M%S").replace(tzinfo=ZoneInfo("Europe/Oslo")).astimezone(timezone.utc) for x in files]
    if FRAME.encode() not in files:
        raise ValueError("Selected public frame is absent from the operator's day archive")
    frame_clock = times[files.index(FRAME.encode())]
    return frame_clock, times, {
        "archive": archive_receipt, "frame_page": selected_receipt, "historical_photo": img_receipt,
        "gallery_time_configuration": config_receipt, "gallery_filename_processing": script_receipt,
        "frame_page_title": page.title.get_text(), "dated_frame_ids_in_archive": len(files),
        "frame_format": encoding, "frame_dimensions": size, "exif_capture_date_fields_present": exif_dates,
        "xmp_capture_fields_present": capture_fields_xmp, "xmp_rights_fields_present": rights_fields_xmp,
        "gallery_nominal_time_utc": frame_clock.isoformat(), "independently_verified_exposure_time": False,
        "gallery_rename_preserves_timestamp_suffix": True,
        "gallery_processing_adds_copyright_to_matching_filenames": b"-Copyright=" in script,
        "operator_license_for_republication_established": False, "image_persisted": False,
    }


def burst_geometry(data):
    points, = data["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    geometry = Polygon([(v["Longitude"], v["Latitude"]) for v in points["Boundary"]["Points"]])
    window = [utc(data["TemporalExtent"]["RangeDateTime"][field]) for field in ("BeginningDateTime", "EndingDateTime")]
    return geometry, window


def spatial_query(client, frame, archive_times):
    raw, raw_receipt = read(client, CMR + "granules.json", 60_000, {"concept_id": "G1618034231-ASF"})
    mother, = json.loads(raw)["feed"]["entry"]
    coordinates = list(map(float, mother["polygons"][0][0].split()))
    raw_geo = Polygon(zip(coordinates[1::2], coordinates[::2]))
    raw_window = [utc(mother[key]) for key in ("time_start", "time_end")]
    all_bursts, all_receipt = read(client, CMR + "granules.umm_json", 300_000, {
        "collection_concept_id": "C2709161906-ASF", "temporal": "2019-06-10T05:28:58Z,2019-06-10T05:29:38Z",
        "bounding_box": "13.6,68.15,14.43,68.58", "page_size": 200,
    })
    data = json.loads(all_bursts)
    if data["hits"] != len(data["items"]):
        raise ValueError("Search results are incomplete")
    candidates = {}
    for item in data["items"]:
        umm = item["umm"]
        attrs = {a["Name"]: a["Values"][0] for a in umm["AdditionalAttributes"]}
        if "_031DC6_" in umm["InputGranules"][0] and attrs.get("POLARIZATION") == "VH":
            candidates[item["meta"]["concept-id"]] = (attrs["BURST_ID_FULL"], *burst_geometry(umm))
    node, node_receipt = read(client, CMR + "concepts/" + NODE_CONCEPT + ".umm_json", 60_000)
    node_geo, node_window = burst_geometry(json.loads(node))
    candidates[NODE_CONCEPT] = ("066_140278_IW3", node_geo, node_window)
    if not candidates[CAMERA_CONCEPT][1].covers(Point(SITE)):
        raise ValueError("Camera is outside its predicted nominal burst")
    coast_bytes, coast_receipt = read(client, LAND, 16_000_000)
    stretch = box(13.65, 68.13, 14.3, 68.54)
    parts = [shape(feature["geometry"]).intersection(stretch) for feature in json.loads(coast_bytes)["features"]]
    land = local_polygon(unary_union([p for p in parts if not p.is_empty]))
    landmarks = []
    for name, identifier in LOCATIONS:
        body, receipt = read(client, GEONAMES, 90_000, {"sok": name, "treffPerSide": 60})
        landmark, *_ = [row for row in json.loads(body)["navn"] if row["stedsnummer"] == identifier]
        position = landmark["representasjonspunkt"]
        x, y = local_point(position["øst"], position["nord"])
        landmarks.append({"name": name, "record_id": identifier, "bearing_degrees": round(degrees(atan2(x, y)) % 360, 3),
                          "distance_km": round(hypot(x, y), 3), "record_receipt": receipt})
    areas = {}
    for radius in (5, 8, 12):
        fan = Polygon([(0, 0)] + [(radius * sin(radians(a)), radius * cos(radians(a))) for a in range(225, 316)])
        nominal_water = fan.difference(land).intersection(local_polygon(raw_geo))
        areas[str(radius)] = {"water_in_mother_km2": round(nominal_water.area, 3),
                             "water_in_each_burst_km2": {key: round(nominal_water.intersection(local_polygon(row[1])).area, 3) for key, row in candidates.items()}}
    matched_bursts = {}
    for concept, (key, geo, window) in candidates.items():
        matched_bursts[concept] = {
            "key": key, "catalogue_utc": [stamp.isoformat() for stamp in window],
            "camera_point_in_burst": geo.covers(Point(SITE)),
            "camera_point_distance_to_burst_km": round(local_polygon(geo).distance(Point(0, 0)), 3),
            "gallery_time_minus_burst_end_s": (frame - window[1]).total_seconds(),
            "nominal_frame_ids_within_catalogue_time": sum(window[0] <= t <= window[1] for t in archive_times),
        }
    return {
        "raw_product": mother["producer_granule_id"], "mother_catalogue_utc": [x.isoformat() for x in raw_window],
        "site_in_mother": raw_geo.covers(Point(SITE)), "gallery_time_minus_mother_end_s": (frame - raw_window[1]).total_seconds(),
        "nominal_frame_ids_within_mother_time": sum(raw_window[0] <= t <= raw_window[1] for t in archive_times),
        "raw_catalogue": raw_receipt, "nearby_burst_catalogue": all_receipt, "node_burst_catalogue": node_receipt,
        "coastline_release": coast_receipt, "bearing_landmarks": landmarks,
        "diagnostic_west_sector_degrees": [225, 315], "intersections_with_diagnostic_sector_water": areas,
        "nearby_physical_VH_bursts": matched_bursts,
        "sector_is_possible_water_not_verified_camera_visibility_or_RD_support": True,
    }


def audit():
    with requests.Session() as client:
        client.auth = lambda request: request
        frame, archive_times, photo = inspect_frame(client)
        geo = spatial_query(client, frame, archive_times)
    rd = runpy.run_path(str(COMMON))["exact_native"](21)
    radar_start = utc(geo["nearby_physical_VH_bursts"][CAMERA_CONCEPT]["catalogue_utc"][0])
    delta_us = round((utc(rd["first_packet_utc"]) - radar_start).total_seconds() * 1_000_000)
    if abs(delta_us) > 15 or rd["swath"] != "IW3":
        raise ValueError("Public group 21 does not match the local camera-region burst catalogue")
    rd["first_packet_minus_catalogue_start_us"] = delta_us
    rd["total_read_response_bytes"] = sum(row["bytes"] for row in rd["receipts"])
    return {"photo": photo, "geography": geo, "native_rd": rd,
            "new_synchronous_boat_labels": 0, "new_formal_scored_area_km2": 0.0, "independent_full_scene_score": None}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.write_text(json.dumps(audit(), indent=2) + "\n", encoding="utf-8")
