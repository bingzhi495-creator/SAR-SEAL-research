"""Bounded independent Puerto Bolívar records and public ADC5 Sentinel-1 validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from pyproj import Transformer
import requests
from shapely.geometry import Point, Polygon
from shapely.ops import transform, unary_union
from urllib3.util import Retry
import zstandard


RAW = "S1A_IW_RAW__0SDV_20220720T233651_20220720T233724_044190_054649_ADC5"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
ECHO = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
        "s1a-iw-raw-s-vv-20220720t233651-20220720t233724-044190-054649.zarr/burst_0/echo/")
PORT = Point(-(80 + 1/3600), -(3 + 15/60 + 55/3600))
FACILITY = Polygon([(611290,9639124), (610952,9639220), (610966,9639464),
                    (611047,9640244), (611941,9639964), (611608,9639609), (611680,9639532)])
METRES = Transformer.from_crs(4326, 32717, always_xy=True).transform
MIRROR = ("https://data.amerigeoss.org/api/3/action/package_show"
          "?id=reporte-movimiento-de-buques-julio")
PORT_LOCATION = "https://www.puertobolivar.gob.ec/la-institucion/ubicacion/"
FACILITY_MAP = ("https://www.dfc.gov/sites/default/files/esia/2022/yilport/Annexes/"
                "EnvironmentalSocialManagement/07_EmergencyPreparednessResponsePlan.pdf#page=18")
PORT_ANNUAL = ("https://www.puertobolivar.gob.ec/wp-content/uploads/2025/06/"
               "informe_de_rendicion_de_cuentas_2024_appb.pdf#page=30")


def bounded(url, limit, *, query=None, admitted=(200,)):
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=.4, status_forcelist=[502,503,504], allowed_methods={"GET"})
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
        with session.get(url, params=query, auth=lambda req: req, timeout=(8,18), stream=True,
                         headers={"Accept-Encoding": "identity"}) as response:
            if response.status_code not in admitted:
                response.raise_for_status()
                raise ValueError("Unexpected public response status")
            success = response.status_code == 200
            prefix = response.raw.read(limit + 1 if success else min(limit, 4096), decode_content=True)
            if success and len(prefix) > limit:
                raise ValueError("Public response exceeded the agreed bound")
            info = dict(url=requests.Request("GET",url,params=query).prepare().url,
                        status=response.status_code, bytes=len(prefix), complete_body=success,
                        sha256=sha256(prefix).hexdigest())
            if response.headers.get("Content-Length","").isdigit():
                info["advertised_content_length"] = int(response.headers["Content-Length"])
            return prefix, info


def decode_echo():
    raw, header_receipt = bounded(ECHO+"zarr.json", 4096)
    layout = json.loads(raw)
    rows, cols = layout["chunk_grid"]["configuration"]["chunk_shape"]
    if layout["data_type"] != "complex64" or layout["codecs"][0]["configuration"]["endian"] != "little":
        raise ValueError("Unexpected complex array encoding")
    if layout["codecs"][1]["name"] != "zstd" or (rows,cols) != (60,2981):
        raise ValueError("The live array layout differs from the pinned public metadata")
    block, payload_receipt = bounded(ECHO+"c/0/0", 1_800_000)
    if payload_receipt.get("advertised_content_length", len(block)) != len(block):
        raise ValueError("The public echo block did not match its announced size")
    decoded = zstandard.ZstdDecompressor().decompress(block, max_output_size=rows*cols*8)
    array = np.frombuffer(decoded, dtype="<c8").reshape(rows,cols)
    if not np.isfinite(array).all() or not np.any(array):
        raise ValueError("The public block failed the finite and nonzero complex IQ checks")
    return dict(array_shape=layout["shape"], storage_chunk_shape=[rows,cols],
                finite_complex_samples=array.size, nonzero_complex_samples=int(np.count_nonzero(array)),
                header=header_receipt, payload=payload_receipt, disk_payload_bytes=0, full_scene_read=False)


def footprint(row):
    polygons = []
    for ring_group in row["polygons"]:
        for ring in ring_group:
            lat_lon = [float(t) for t in ring.split()]
            polygons.append(Polygon(zip(lat_lon[1::2],lat_lon[::2])))
    area = unary_union(polygons)
    if not area.is_valid or area.is_empty:
        raise ValueError("CMR published an unusable geometry")
    return area


def clock(text):
    if text.endswith("Z"):
        text=text[:-1]+"+00:00"
    return datetime.fromisoformat(text)


def catalogue():
    raw, raw_receipt = bounded(CMR, 60_000, query={"provider":"ASF","producer_granule_id":RAW,"page_size":10})
    entries = json.loads(raw)["feed"]["entry"]
    if not entries or any(item["producer_granule_id"] != RAW for item in entries):
        raise ValueError("Exact raw catalogue identity failed")
    parent = entries[0]
    polygon = footprint(parent)
    start, end = (clock(parent[key]) for key in ("time_start","time_end"))
    if any(not polygon.equals(footprint(item)) or (start,end) != tuple(
           clock(item[key]) for key in ("time_start","time_end")) for item in entries):
        raise ValueError("Exact raw catalogue duplicates are inconsistent")
    metric_parent = transform(METRES, polygon)
    coastal_box = ",".join(str(k) for k in (PORT.x-.04, PORT.y-.04, PORT.x+.04, PORT.y+.04))
    span = ",".join(t.isoformat() for t in (start-timedelta(minutes=1),end+timedelta(minutes=1)))
    bursts, burst_receipt = bounded(CMR, 400_000, query={"collection_concept_id":"C2709161906-ASF",
        "temporal":span,"bounding_box":coastal_box,"page_size":200})
    groups = json.loads(bursts)["feed"]["entry"]
    if len(groups) >= 200:
        raise ValueError("Burst catalogue capped")
    intersecting = []
    for item in groups:
        same_datatake = any("_044190_054649_" in link.get("href","") for link in item.get("links",[]))
        if not same_datatake:
            continue
        first,last = (clock(item[key]) for key in ("time_start","time_end"))
        geometry = footprint(item)
        if transform(METRES, geometry).intersects(FACILITY):
            intersecting.append(dict(id=item["id"],title=item["title"],start_utc=first.isoformat(),
                                     stop_utc=last.isoformat(), mother_time_overlap=first <= end and last >= start,
                                     includes_reference_point=geometry.covers(PORT)))
    return dict(raw_id=RAW, duplicates=[entry["id"] for entry in entries], raw_catalogue=raw_receipt,
                acquisition_utc=[start.isoformat(),end.isoformat()], utc_minus_5_clock=[
                    t.astimezone(timezone(timedelta(hours=-5))).isoformat() for t in (start,end)],
                raw_covers_official_port_point=polygon.covers(PORT),
                raw_covers_official_facility_polygon=metric_parent.covers(FACILITY),
                reference_point_to_mother_edge_km=round(metric_parent.boundary.distance(transform(METRES, PORT))/1000,3),
                port_point_source=PORT_LOCATION, port_facility_source=FACILITY_MAP,
                burst_catalogue=burst_receipt, port_box_catalogue_entries=len(groups),
                raw_datatake_nominal_bursts_intersecting_port_facility=intersecting)


def port_reference():
    raw, package_receipt = bounded(MIRROR, 24_000)
    package = json.loads(raw)["result"]
    resources = {}
    for item in package["resources"]:
        url = item["url"]
        parts = urlsplit(url)
        if parts.hostname not in {"datosabiertos.gob.ec","www.datosabiertos.gob.ec"} or parts.query:
            raise ValueError("Unexpected third-party or signed file path in the public catalogue")
        _, proof = bounded(url, 24_000, admitted=(200,401,403,404))
        resources[item["format"]+":"+str(item["position"])] = dict(
            title=item["name"], format=item["format"], declared_bytes=item["size"], source_response=proof)
    if sorted(item["declared_bytes"] for item in resources.values()) != [338,4835,4875]:
        raise ValueError("July 2022 public archive resource manifest differs from the pinned publication")
    return dict(record=package_receipt, package_id=package["id"], rights=package["license_url"],
                declared_purpose=package["notes"], published_files=resources,
                annual_report_source=PORT_ANNUAL, july_2022_reported_arrivals=28,
                individual_event_times_verified=False, matching_vessel_status="unknown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(3) as pool:
        radar = pool.submit(catalogue)
        echo = pool.submit(decode_echo)
        external = pool.submit(port_reference)
        report = dict(radar=radar.result(), echo=echo.result(), reference=external.result(),
                      added_reference_labels=0, full_area_detector_scored=False,
                      persisted_third_party_payloads_or_vessel_identities=False)
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
