"""Check public metadata alternatives to LS-SSDD and independent civilian Kaohsiung references."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from math import cos, radians
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.parse import urlsplit
import zipfile

import numpy as np
import requests
import shapely
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform


RAW = "S1A_IW_RAW__0SDV_20200616T181808_20200616T181841_033046_03D3F4_8D3A"
ESA_SAMPLE_NAMES = (
    "S1A_IW_RAW__0SDV_20200608T101309_20200608T101341_032924_03D05A_A50C",
    "S1B_S3_RAW__0SDV_20200615T162409_20200615T162435_022046_029D76_F3E6",
)
CLS = "https://nas-ext.cls.fr/sharing/jybkQ83QE"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
PEPS = "https://peps.cnes.fr/resto/api/collections/S1/search.json"
FISH = "https://www.fa.gov.tw/redirect_file.php?id=20824&theme=GIO_others"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
UMBRA = (
    "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/"
    "00174818-00fe-4c89-bf45-cc6149253707/2023-04-15-01-17-56_UMBRA-05/"
    "2023-04-15-01-17-56_UMBRA-05.stac.v2.json"
)
CRUISE = "https://tpapim-es.twport.com.tw:8065/v1.0/TcsNetOpenApi/GetPastYearsReport"


def read(url, cap, params=None, fail_ok=False, trust_env=True):
    with requests.Session() as session:
        session.trust_env = trust_env
        session.auth = lambda req: req
        with session.get(url, params=params, timeout=(6, 11), stream=True, allow_redirects=url == FISH,
                         headers={"Accept-Encoding": "identity"}) as response:
            raw = response.raw.read(cap + 1, decode_content=True)
            status = response.status_code
            if not fail_ok:
                response.raise_for_status()
            record = dict(status=status, received_bytes=len(raw), capped=len(raw) > cap,
                          content_type=response.headers.get("Content-Type"),
                          redirect_host=urlsplit(response.headers.get("Location", "")).netloc,
                          response_sha256=sha256(raw).hexdigest())
    if record["capped"] and not fail_ok:
        raise ValueError("Scoped download is larger than the declared limit")
    return raw, record


def original_examples(name):
    b, evidence = read(CMR, 12_000, dict(provider="ASF", producer_granule_id=name, page_size=5))
    matches = json.loads(b)["feed"]["entry"]
    polygons = {tuple(item["polygons"][0]) for item in matches if item["producer_granule_id"] == name}
    if len(polygons) != 1 or len(matches) >= 5:
        raise ValueError("Could not establish a unique official sample footprint")
    ring, = next(iter(polygons))
    v = [float(i) for i in ring.split()]
    shape_ = Polygon(zip(v[1::2], v[::2]))
    return dict(product=name, catalog_response=evidence, raw_footprint_bbox=shape_.bounds,
                matching_ls_ssdd=False, catalogue_record_count=len(matches))


def archive_probe_repository():
    options = dict(productIdentifier=RAW, maxRecords=5)
    cases = (("cnes_peps_exact_catalogue", PEPS, options, True),
             ("esa_cls_sample_sharing", CLS, None, False),
             ("port_historical_cruise_endpoint", CRUISE, {"pid": 41}, True))
    results = {}
    for name, url, params, trust in cases:
        try:
            response, info = read(url, 1_024, params, fail_ok=True, trust_env=trust)
            results[name] = dict(resource=url, public_query=params, **info)
        except requests.RequestException as exc:
            results[name] = dict(resource=url, public_query=params, error=type(exc).__name__)
    return results


def read_fishing(name, polygon):
    raw, summary = read(FISH, 160_000)
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        member, = archive.infolist()
        if not member.filename.lower().endswith(".kml") or member.file_size > 800_000:
            raise ValueError("Fishing port archive member exceeds its declared format or byte scope")
        root = ET.fromstring(archive.read(member))
    records = []
    names = set()
    lon_factor = 111320. * cos(radians(polygon.centroid.y))

    def local_m(x, y):
        return np.asarray(x) * lon_factor, np.asarray(y) * 110950.

    radar = transform(local_m, polygon)
    for place in root.findall(".//{*}Placemark"):
        names.add(place.findtext("{*}name", ""))
        for node in place.findall(".//{*}Polygon/{*}outerBoundaryIs/{*}LinearRing/{*}coordinates"):
            points = [list(map(float, part.split(",")[:2])) for part in node.text.split()]
            records.append(shapely.make_valid(Polygon(points)))
        for node in place.findall(".//{*}Point/{*}coordinates"):
            records.append(Point(list(map(float, node.text.strip().split(",")[:2]))))
    if not records or any(geometry.is_empty for geometry in records):
        raise ValueError("Missing publicly catalogued fishing port geometries")
    return dict(source=FISH, radar_case=name, named_places=len(names), geometry_entries=len(records),
                entries_intersecting=sum(geometry.intersects(polygon) for geometry in records),
                nearest_distance_m=round(min(transform(local_m, shape_).distance(radar) for shape_ in records), 3),
                name_or_position_records_saved=0, **summary)


def search_optical(polygon, timestamp, half_window):
    times = [timestamp + sign*half_window for sign in (-1, 1)]
    bounds = ",".join(map(str, polygon.bounds))
    query = dict(bbox=bounds, collections="sentinel-2-l2a,landsat-c2-l2", limit=30,
                 datetime="/".join(datetime.isoformat(item) for item in times))
    pages = []
    features = {}
    endpoint = EARTH_SEARCH
    for _ in range(3):
        payload, evidence = read(endpoint, 90_000, query)
        row = json.loads(payload)
        pages.append(evidence)
        features.update({item["id"]: item for item in row["features"]})
        next_links = [link for link in row["links"] if link["rel"] == "next"]
        if not next_links:
            break
        next_link, = next_links
        endpoint = next_link["href"]
        if urlsplit(endpoint)._replace(query="").geturl() != EARTH_SEARCH or next_link.get("method") != "GET":
            raise ValueError("Expected a same-host catalogue pagination cursor")
        query = None
    else:
        raise ValueError("Optical result exceeds bounded catalogue pagination")
    hits = []
    for feature in features.values():
        props = feature["properties"]
        instant = datetime.fromisoformat(props["datetime"].replace("Z", "+00:00"))
        if polygon.intersects(shapely.force_2d(shape(feature["geometry"]))):
            hits.append(dict(product=feature["id"], utc=instant.isoformat(),
                             cloud_cover_percent=props.get("eo:cloud_cover"),
                             delta_reference_seconds=(instant-timestamp).total_seconds()))
    return dict(half_window_seconds=half_window.total_seconds(), pages=pages, intersections=hits)


def run():
    with ThreadPoolExecutor(6) as executor:
        checks = executor.submit(archive_probe_repository)
        samples = [executor.submit(original_examples, name) for name in ESA_SAMPLE_NAMES]
        raw, meta = read(UMBRA, 22_000)
        scene = json.loads(raw)
        polygon = shapely.force_2d(shape(scene["geometry"]))
        epoch = datetime.fromisoformat(scene["properties"]["datetime"].replace("Z", "+00:00"))
        sensors = [executor.submit(search_optical, polygon, epoch, span) for span in (timedelta(minutes=30), timedelta(hours=6))]
        geo = executor.submit(read_fishing, scene["id"], polygon)
        return dict(ls_ssdd_exact_raw_catalogue_identity=RAW, alternative_archive_results=checks.result(),
                    distinct_official_esa_examples=[future.result() for future in samples],
                    kaohsiung=dict(radar_stac=UMBRA, stac_item_id=scene["id"], radar_footprint_bbox=polygon.bounds,
                                   midpoint_utc=epoch.isoformat(), stac_response=meta,
                                   fishing_harbors=geo.result(), optical_catalogue=[future.result() for future in sensors]),
                    original_scene_signal_read_bytes=0, pixels_saved=0, independent_vessel_references_added=0)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    result = run()
    p.parse_args().output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True), flush=True)
