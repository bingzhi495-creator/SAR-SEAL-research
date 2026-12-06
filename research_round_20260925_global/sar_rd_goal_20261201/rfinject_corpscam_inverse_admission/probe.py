"""Join the anonymous RFInject IW parent cohort to official CorpsCam deployment regions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
import xml.etree.ElementTree as ET

from PIL import Image
from pyproj import Geod
import requests
from shapely.geometry import Polygon, box

CORPS = "https://coastalimaging.erdc.dren.mil/"
VIEWER = CORPS + "viewers/CorpsCam_Viewer_Public.html"
TREE = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
HF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
US_REGIONS = {
    "east_coast": (-85, 23, -65, 45),
    "pacific_coast": (-127, 29, -116, 48),
    "hawaii": (-161, 18, -154, 23),
    "great_lakes": (-93, 40.5, -74, 50),
    "inland_southeast": (-92, 30, -80, 38),
    "gulf_coast": (-99, 23, -80, 31),
}
SITE_REGIONS = {
    "east_coast": (
        "FrfTower", "Lynnhaven", "AvalonPier", "manasquan", "FrfNorth", "JennettesPier",
        "CherryGrove", "WilloughbySpit", "VbFishingPier", "follybeach02", "newsmyrna",
        "FollyBeach", "fireisland", "CraneyIsland", "NaoOffice", "PrincessAnne",
        "bostonharbor", "mauriceriver", "lewesudel", "indianriverdeldot",
        "barnegatlighthouse", "croatanbeach", "gullisland", "atlanticcitybeach",
    ),
    "pacific_coast": ("solanabeach", "sanclemente02"),
    "hawaii": ("SunsetBeach",),
    "great_lakes": ("stjoseph", "indianadunes", "indianadunescs", "holland"),
    "inland_southeast": ("carters01", "okatibbee", "wilkins", "bufordph"),
    "gulf_coast": ("LidoKey02",),
}
NARROW = {
    "pacific_coast": (-118, 32, -116, 34),
    "great_lakes": (-88.5, 41.2, -84.5, 43.6),
}
PARENT = re.compile(r"^S1([ABC])_IW_RAW__0S[SD][HV]_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_")
BUCKET = re.compile(r"^s1([abc])-iw-raw-s-(?:hh|hv|vv|vh)-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})\.zarr$")
CONTROL = "S1B_IW_RAW__0SDV_20210112T015119_20210112T015152_025115_02FD69_9E4B"
UTC = timezone.utc


def read(url, limit, params=None, ranges=None):
    headers = {"Accept-Encoding": "identity"}
    if ranges:
        headers["Range"] = ranges
    with requests.get(
        url, params=params, headers=headers, timeout=(8, 18), auth=lambda request: request,
        stream=True,
    ) as response:
        response.raise_for_status()
        payload = response.raw.read(limit + 1, decode_content=True)
        if len(payload) > limit:
            raise ValueError(f"Response too long for {url}")
        return payload, {
            "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
            "status": response.status_code, "pagination": response.headers.get("Link"),
            "content_range": response.headers.get("Content-Range"),
        }


def payload_parents():
    body, proof = read(TREE, 50_000, {"recursive": "false", "limit": 500})
    directories = [row["path"] for row in json.loads(body) if row["type"] == "directory"]
    cohort = {BUCKET.match(name).groups(): name for name in directories}
    assert len(cohort) == 145 == len(directories) and not proof["pagination"]
    return cohort, proof


def known_footprints(source, bucket):
    source_body = source.read_bytes()
    cache = json.loads(source_body)
    rows = {}
    for row in cache["queries"]:
        name = row["source"].removesuffix(".SAFE")
        groups = tuple(part.lower() for part in PARENT.match(name).groups())
        bounds = parse_qs(urlsplit(row["receipt"]["url"]).query)["bbox"][0]
        rows[name] = {"bbox": box(*map(float, bounds.split(","))), "key": groups}
    assert set(bucket) == {row["key"] for row in rows.values()}
    assert len(rows) == cache["complete_known_parent_count"] == 145
    return rows, sha256(source_body).hexdigest()


def station_roster():
    body, proof = read(VIEWER, 200_000)
    segment = body.decode("utf-8").split("let STATIONS = [", 1)[1].split("\n];", 1)[0]
    stations = {}
    for match in re.finditer(r'\{\s*id:"([^"]+)"(.*?)(?=\{\s*id:|\Z)', segment, re.S):
        name, config = match.groups()
        first, last = re.search(r'first:"([\d-]+)",\s*last:(null|"[\d-]+")', config).groups()
        normalize = lambda text: datetime.strptime(text.strip('"'), "%Y-%m-%d").date()
        place = re.search(r'place:"([^"]+)"', config).group(1)
        stations[name] = {
            "first_viewer_day": normalize(first).isoformat(),
            "last_viewer_day": normalize(last).isoformat() if last != "null" else None,
            "published_place": place,
        }
    assert set(stations) == set(sum(SITE_REGIONS.values(), ())) and len(stations) == 36
    return stations, proof


def cmr_polygon(name):
    body, proof = read(CMR, 12_000, {"provider": "ASF", "producer_granule_id": name})
    row, = [row for row in json.loads(body)["feed"]["entry"] if row["title"] == name + "-RAW"]
    values = list(map(float, row["polygons"][0][0].split()))
    outline = Polygon(zip(values[1::2], values[::2]))
    return outline, {"start_utc": row["time_start"], "end_utc": row["time_end"], "query": proof}


def space_join(rows):
    result = {}
    geod = Geod(ellps="WGS84")
    for region, extent in US_REGIONS.items():
        proxy = box(*extent)
        broad = [name for name, row in rows.items() if row["bbox"].intersects(proxy)]
        data = []
        for name in broad:
            shape, metadata = cmr_polygon(name)
            extent_narrow = NARROW[region]
            disjoint = not shape.intersects(box(*extent_narrow))
            assert disjoint
            west, south, east, north = shape.bounds
            region_west, region_south, region_east, region_north = extent_narrow
            longitude_gap = max(region_west - east, west - region_east, 0)
            latitude_boundaries = (region_north, south) if region_north < south else (north, region_south)
            latitude_gap = max(region_south - north, south - region_north, 0)
            separation = {}
            if longitude_gap:
                midpoint = (north + south) / 2
                _, _, along_axis = geod.inv(0, midpoint, longitude_gap, midpoint)
                separation["longitude"] = {
                    "degrees": round(longitude_gap, 6), "approx_km_at_raw_mid_latitude": round(along_axis / 1000, 3),
                }
            if latitude_gap:
                _, _, along_axis = geod.inv(0, latitude_boundaries[0], 0, latitude_boundaries[1])
                separation["latitude"] = {"degrees": round(latitude_gap, 6), "km_along_meridian": round(along_axis / 1000, 3)}
            data.append({
                "official_parent": name, "cmr": metadata, "raw_bbox_wsen": [west, south, east, north],
                "disjoint_from_all_site_region_envelopes": disjoint,
                "site_screen_axis_separation": separation,
            })
        result[region] = {
            "conservative_broad_box_wsen": extent,
            "narrower_deployed_site_box_wsen": NARROW.get(region),
            "viewer_station_count": len(SITE_REGIONS[region]),
            "raw_broad_hits": data,
        }
    return result


def north_america_positive_control():
    day = "2021_01_12"
    folder = f"Raw/Obliques/c5/{day}/"
    station = CORPS + "SunsetBeach/"
    body, archive_proof = read(station, 40_000, {"prefix": folder, "list-type": 2, "max-keys": 100})
    dom = ET.fromstring(body)
    assert dom.findtext("{*}IsTruncated") == "false"
    paths = [row.findtext("{*}Key") for row in dom.findall("{*}Contents")
             if row.findtext("{*}Key").endswith(".snap.jpg")]
    utc = [datetime.strptime(path.split("/")[-1][:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC) for path in paths]
    radar_t0 = datetime(2021, 1, 12, 1, 51, 19, tzinfo=UTC)
    radar_t1 = datetime(2021, 1, 12, 1, 51, 52, tzinfo=UTC)
    gap = [max((radar_t0 - t).total_seconds(), (t - radar_t1).total_seconds(), 0) for t in utc]
    best = min(range(len(paths)), key=gap.__getitem__)
    jpeg, proof = read(station + paths[best], 65_536, ranges="bytes=0-65535")
    assert proof["status"] == 206 and jpeg.startswith(b"\xff\xd8")
    with Image.open(BytesIO(jpeg)) as image:
        exif = image.getexif()
        capture_fields = [code for code in (306, 36867, 36868, 36881, 36882)
                          if code in exif or code in exif.get_ifd(34665)]
        size = image.size
    return {
        "station": "SunsetBeach", "day": day.replace("_", "-"),
        "not_geographically_matched": True, "snapshot_count": len(paths),
        "clock_from_object_name_utc": utc[best].isoformat(), "gap_to_mother_directory_seconds": gap[best],
        "snapshot_dimensions_xy": size, "capture_exif_tag_codes_present": capture_fields,
        "archive_query": archive_proof, "jpeg_range": proof, "snapshot_key": paths[best],
    }


def rf_control(bucket, rows):
    name = bucket[rows[CONTROL]["key"]]
    base = f"{HF}{name}/burst_0/"
    header, header_proof = read(base + "zarr.json", 18_000, ranges="bytes=0-17999")
    coarse = int(re.search(rb'"coarse_time":\s*(\d+)', header).group(1))
    fine = float(re.search(rb'"fine_time":\s*([\d.]+)', header).group(1))
    utc = datetime(1980, 1, 6, tzinfo=UTC) + timedelta(seconds=coarse - 18 + fine)
    body, echo_proof = read(base + "echo/zarr.json", 4096)
    dimensions = json.loads(body)
    chunk, chunk_proof = read(base + "echo/c/0/0", 1024, ranges="bytes=0-1023")
    assert header_proof["status"] == chunk_proof["status"] == 206
    assert dimensions["data_type"] == "complex64" and chunk.startswith(bytes.fromhex("28b52ffd"))
    return {
        "parent": CONTROL, "anonymous_directory": name, "group": 0,
        "first_native_packet_gps_to_utc": utc.isoformat(),
        "echo_shape": dimensions["shape"], "first_packet_header_range": header_proof,
        "echo_config": echo_proof, "echo_compressed_prefix": chunk_proof,
        "decoded_echo_samples": 0,
    }


def main(cohort_file, destination):
    with ThreadPoolExecutor(max_workers=3) as executor:
        camera = executor.submit(station_roster)
        rf = executor.submit(payload_parents)
        control = executor.submit(north_america_positive_control)
        stations, camera_proof = camera.result()
        bucket, rf_proof = rf.result()
        rows, cohort_hash = known_footprints(cohort_file, bucket)
        region = executor.submit(space_join, rows)
        native = executor.submit(rf_control, bucket, rows)
        time_control = control.result()
        regions = region.result()
        native_proof = native.result()
    result = {
        "rfinject_root_listing": rf_proof, "rfinject_author_folders": len(bucket),
        "verified_mother_bbox_input_sha256": cohort_hash,
        "viewer_station_index": camera_proof, "viewer_station_count": len(stations),
        "station_dates": stations, "spatial_screen": regions,
        "station_products_final_geographic_candidates": 0, "camera_control": time_control,
        "native_access_control": native_proof, "new_eligible_area_km2": 0, "new_eligible_capture_dates": 0,
        "waves_or_images_saved": False,
    }
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=folder.parent / "rfinject_full_optical_catalogue_join" / "earth_search.json")
    parser.add_argument("--output", type=Path, default=folder / "receipt.json")
    args = parser.parse_args()
    main(args.cohort, args.output)
