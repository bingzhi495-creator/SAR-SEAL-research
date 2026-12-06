"""Audit anonymous, non-AIS civilian harbor reference admission to native IW RD."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from math import cos, radians
from pathlib import Path
import re
import runpy
import tarfile
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import zlib

import requests
from shapely.geometry import Point
from shapely.ops import transform


HERE = Path(__file__).resolve().parent
SOURCES = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
MUT_TAR = (
    "https://data.archive.sigma2.no/dataset/d3c38c16-e692-42d8-b785-68654a0d5439/"
    "download/Maritime%20Urban%20Tracking%20Maneuver%201.tar.gz"
)
MV2 = "https://sites.google.com/view/multi-view-maritime-vision/home/download"
POHANG = "https://pohang-canal-dataset.s3.amazonaws.com/"
DEUTERONOISE = (
    "https://raw.githubusercontent.com/Ignasinou/deuteronoise-dataset-preview/"
    "817d0f4f7ab28278fb62e5915090f72de9fec8dc/"
)
TABLES = {
    "Espai Vela": "data/BCN_EspaiVela_N/BCN_EspaiVela_N_metadata.csv",
    "Venice sample": "data/IT_Venice_QN/IT_Venice_QN_metadata.csv",
    "Constanta": "data/RO_Constanta_N/RO_Constanta_N.csv",
}
SITES = {
    "Trondheim": (10.3988, 63.4373, 10),
    "Ulsan": (129.381, 35.508, 35),
    "Pohang": (129.394, 36.048, 35),
    "Espai Vela": (2.18729, 41.36358, 10),
    "Venice AqualAlta": (12.45, 45.4, 10),
    "Venice Chioggia": (12.25943, 45.22648, 10),
    "Constanta": (28.66854, 44.14648, 10),
}


def anonymous(req):
    return req


def read(url, limit, params=None, byte_range=False):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = f"bytes=0-{limit - 1}"
    with requests.get(url, params=params, headers=headers, stream=True,
                      timeout=(9, 20), auth=anonymous) as response:
        response.raise_for_status()
        if byte_range:
            expected = rf"bytes 0-{limit - 1}/\d+"
            if response.status_code != 206 or not re.fullmatch(
                expected, response.headers.get("Content-Range", "")
            ):
                raise ValueError("Public archive did not honor the requested range")
        body = response.raw.read(limit + 1, decode_content=True)
        if len(body) > limit:
            raise ValueError("Exceeded anonymous transfer budget")
        if byte_range and len(body) != limit:
            raise ValueError("Incomplete anonymous archive prefix")
        return body, {
            "url": response.url.split("?")[0], "status": response.status_code,
            "bytes": len(body), "sha256": sha256(body).hexdigest(),
            "content_range": response.headers.get("Content-Range"),
            "cmr_hits": response.headers.get("CMR-Hits"),
        }


def time_utc(ns):
    secs, ns = divmod(ns, 10**9)
    return datetime.fromtimestamp(secs, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{ns:09d}Z"


def tar_clock():
    raw, receipt = read(MUT_TAR, 2 * 1024**2, byte_range=True)
    archive = zlib.decompressobj(wbits=31).decompress(raw, 8 * 1024**2)
    headers, complete = [], []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        try:
            for member in tar:
                field = re.search(r"/(\d{19})_(left|right)\.jpg$", member.name)
                if field is None:
                    continue
                utc = time_utc(int(field[1]))
                headers.append(utc)
                if member.offset_data + member.size <= len(archive):
                    jpeg = tar.extractfile(member).read(4)
                    if not jpeg.startswith(b"\xff\xd8\xff"):
                        raise ValueError("Complete member did not have a JPEG header")
                    complete.append(utc)
        except tarfile.ReadError as error:
            if "unexpected end of data" not in str(error):
                raise
    if not complete:
        raise ValueError("No complete MUT member in the tested sample")
    return {
        "archive": receipt, "gzip_bytes_expanded": len(archive),
        "complete_jpeg_members": len(complete), "frame_timestamp_headers": len(headers),
        "complete_frame_first_utc": min(complete), "complete_frame_last_utc": max(complete),
        "archive_dates_from_author": ["2024-07-17", "2024-07-19"],
        "navigation_members_read": 0, "flight_looked_up_in_cmr": True,
    }


def mobile_inventories():
    body, lead = read(MV2, 500_000)
    links = re.findall(rb'href="([^"]+)"', body)
    form = [href.decode() for href in set(links) if href.startswith(b"https://docs.google.com/forms/")]
    mv2 = {"receipt": lead, "request_form_links": sorted(form),
           "archive_hrefs": sum(
               link.startswith((b"https://drive.google.com/file/", b"https://drive.usercontent.google.com/"))
               for link in set(links)
           )}
    payload, receipt = read(POHANG, 125_000, params={"list-type": 2, "max-keys": 100})
    root = ET.fromstring(payload)
    keys = [node.text for node in root.findall(".//{*}Contents/{*}Key")]
    if root.find("{*}IsTruncated").text != "false":
        raise ValueError("Pohang public directory is truncated")
    types = Counter(k.rsplit("/", 1)[-1] for k in keys if k.endswith(".zip"))
    return mv2, {"receipt": receipt, "all_keys": len(keys),
                 "scenario_names": sorted({p.split("/")[0] for p in keys if p.startswith("pohang")}),
                 "radar_archives": types["radar.zip"], "navigation_archives": types["navigation.zip"]}


def acoustic_previews():
    out = {}
    for site, path in TABLES.items():
        body, receipt = read(DEUTERONOISE + path, 8_000)
        lines = body.decode("utf-8-sig").splitlines()
        delimiter = ";" if lines[0].count(";") > lines[0].count(",") else ","
        rows = list(csv.DictReader(lines, delimiter=delimiter))
        file_dates = [re.search(r"_(\d{8})_\d{6}_", row["audio_file"])[1] for row in rows]
        out[site] = {
            "receipt": receipt, "verified_event_rows": len(rows),
            "unique_audio_files": len({row["audio_file"] for row in rows}),
            "filename_calendar_days": sorted(set(file_dates)),
            "header_has_geodetic_position": bool(set(rows[0]) & {"latitude", "longitude", "lat", "lon"}),
            "clock_columns": [name for name in rows[0] if name.endswith("_event")],
        }
    return out


def geometry(rf):
    values = {}
    for name, (longitude, latitude, radius) in SITES.items():
        def scaled(x, y, z=None):
            return (x - longitude) * 111 * cos(radians(latitude)), (y - latitude) * 111

        # A local metric approximation is sufficient for screening. This is
        # neither a radar search mask nor an acoustic sensitivity footprint.
        distances = {product: transform(scaled, geom).distance(Point(0, 0))
                     for product, geom in rf.items()}
        first = min(distances, key=distances.get)
        values[name] = {
            "radius_km": radius, "nearest_nominal_footprint": first,
            "nearest_approx_distance_km": round(distances[first], 3),
            "products_in_radius": sorted(product for product, value in distances.items() if value <= radius),
        }
    return values


def cmr_query(site, day, spatial, value):
    query = {
        "collection_concept_id[]": ["C1214470561-ASF", "C1327985647-ASF"],
        "page_size": 150, spatial: value,
        "temporal": f"{day}T00:00:00Z,{day}T23:59:59Z",
    }
    raw, receipt = read(CMR, 1_000_000, params=query)
    rows = json.loads(raw)["feed"]["entry"]
    if len(rows) != int(receipt["cmr_hits"]):
        raise ValueError("CMR search unexpectedly has more pages")
    return {"site": site, "day": day, "spatial_constraint": spatial, "receipt": receipt,
            "iw_raw": sorted(({"short_name": row["title"], "concept": row["id"],
                               "start_utc": row["time_start"], "end_utc": row["time_end"]}
                              for row in rows if "_IW_RAW_" in row["title"]),
                             key=lambda row: row["start_utc"])}


def nominal_barcelona_delivery(rows):
    candidates = [item["concept"] for row in rows if row["site"] == "Espai Vela"
                  for item in row["iw_raw"]]
    if candidates != ["G3162760361-ASF"]:
        raise ValueError("Official Barcelona nominal candidates changed")
    raw, receipt = read(CMR.replace(".json", ".umm_json"), 100_000,
                        params={"concept_id": candidates[0]})
    umm = json.loads(raw)["items"][0]["umm"]
    source, = (rel["URL"] for rel in umm["RelatedUrls"] if rel["Type"] == "GET DATA")
    if urlparse(source).hostname != "datapool.asf.alaska.edu":
        raise ValueError("Unexpected official delivery host")
    hops = []
    for _ in range(3):
        with requests.get(source, headers={"Accept-Encoding": "identity", "Range": "bytes=0-255"},
                          allow_redirects=False, stream=True, timeout=(9, 20),
                          auth=anonymous) as reply:
            host = urlparse(source).hostname
            hops.append({"status": reply.status_code, "host": host,
                         "content_range": reply.headers.get("Content-Range")})
            if not reply.is_redirect:
                if reply.status_code == 206:
                    body = reply.raw.read(257)
                    is_zip = len(body) == 256 and body.startswith(b"PK\x03\x04")
                else:
                    body = reply.raw.read(256)
                    is_zip = False
                return {"cmr_record": receipt, "granule": umm["GranuleUR"],
                        "temporal_extent": umm["TemporalExtent"],
                        "http_chain": hops, "terminal_transfer_bytes": len(body),
                        "anonymous_zip_prefix_verified": is_zip}
            target = reply.headers["Location"]
        if urlparse(target).hostname not in {"sentinel1.asf.alaska.edu", "urs.earthdata.nasa.gov"}:
            raise ValueError("Unexpected anonymous redirect host")
        source = target
    raise ValueError("Unresolved bounded anonymous redirect")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rf = SOURCES["registry"](args.catalog_cache)
    jobs = [("Trondheim", day, key, value)
            for day in ("2024-07-17", "2024-07-18", "2024-07-19")
            for key, value in (("point", "10.3988,63.4373"),
                               ("bounding_box", "10.24,63.34,10.55,63.52"))]
    jobs.extend([
        ("Espai Vela", day, "point", "2.18729,41.36358")
        for day in ("2024-07-17", "2024-07-18")
    ])
    jobs.extend([
        ("Venice AqualAlta", "2024-03-12", "point", "12.45,45.4"),
        ("Venice Chioggia", "2024-03-12", "point", "12.25943,45.22648"),
        ("Constanta", "2024-09-06", "point", "28.66854,44.14648"),
    ])
    with ThreadPoolExecutor(max_workers=6) as pool:
        mut = pool.submit(tar_clock)
        mobile = pool.submit(mobile_inventories)
        audio = pool.submit(acoustic_previews)
        cmr = [pool.submit(cmr_query, *job) for job in jobs]
        print("reference requests sent", flush=True)
        mv2, pohang = mobile.result()
        summary = {
            "rfinject_parent_count": len(rf), "nominal_geometry": geometry(rf),
            "trondheim_mut": mut.result(), "ulsan_mv2": mv2, "pohang": pohang,
            "acoustic_previews": audio.result(),
            "raw_cmr": [work.result() for work in cmr],
            "formal_independent_score": False, "new_validated_water_area_km2": 0,
            "raw_radar_samples_read": 0,
        }
    summary["barcelona_raw_delivery"] = nominal_barcelona_delivery(summary["raw_cmr"])
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                           encoding="utf8", newline="\n")
    print(f"Wrote {args.output.name}", flush=True)


if __name__ == "__main__":
    main()

