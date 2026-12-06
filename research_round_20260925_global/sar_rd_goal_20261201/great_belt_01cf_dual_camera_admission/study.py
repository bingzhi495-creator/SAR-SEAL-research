"""Verify the dated DTU shore-camera sample against the published Sentinel-1 IW RAW catalogue."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re
import struct
from urllib.parse import urlsplit
import zlib

from shapely.geometry import Point, box, shape
import requests

RECORD = "https://zenodo.org/records/21218315"
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ASF_CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RF_BUCKET = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
RAW = "S1A_IW_RAW__0SDV_20251122T165311_20251122T165343_061993_07C123_01CF"
CAMERAS = ("Sprogoe", "Storebaelt_East")
IMAGE = re.compile(r"^([^/]+)/images/(\d+)\.jpg$")
ROI = box(10.75, 55.24, 11.29, 55.47)
ZIP_SIZE = 716827300


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def timestamp(value):
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def fetch(url, limit=100000, *, params=None, range_header=None, inspect_only=False):
    headers = {"Accept-Encoding": "identity"}
    if range_header is not None:
        headers["Range"] = range_header
    for attempt in range(3):
        try:
            with requests.get(url, params=params, headers=headers, stream=True,
                              auth=lambda req: req, timeout=(8, 20)) as response:
                caps = dict(status=response.status_code,
                            response_host=urlsplit(response.url).hostname,
                            returned_range=response.headers.get("Content-Range"))
                if response.ok and not inspect_only:
                    raw = response.raw.read(limit + 1, decode_content=True)
                    if len(raw) > limit:
                        raise ValueError("Exceeded response cap")
                    return raw, caps | {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
                return b"", caps | {"bytes": 0}
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise


def get_json(url, **kwargs):
    data, receipt = fetch(url, **kwargs)
    if not data:
        raise ValueError(f"Empty JSON response from {url}: {receipt}")
    return json.loads(data), receipt


def camera_index():
    url = RECORD + "/files/cameras.zip"
    receipts = []

    def window(first, last):
        if first < 0 or last - first > 2_100_000:
            raise ValueError("Camera range is outside the permitted bounds")
        data, proof = fetch(url, last - first + 1, range_header=f"bytes={first}-{last}")
        wanted = f"bytes {first}-{last}/{ZIP_SIZE}"
        if proof["status"] != 206 or proof["returned_range"] != wanted or len(data) != last - first + 1:
            raise ValueError("Exact camera range was not returned")
        receipts.append(proof)
        return data

    tail = struct.unpack("<4s4H2LH", window(ZIP_SIZE - 22, ZIP_SIZE - 1))
    marker, disk1, disk2, on_disk, total, size, offset, comment = tail
    if marker != b"PK\x05\x06" or disk1 or disk2 or comment or on_disk != total:
        raise ValueError("Expected a single ordinary ZIP file")
    data = window(offset, offset + size - 1)
    entries, position = {}, 0
    for _ in range(total):
        item = struct.unpack_from("<4s6H3I5H2I", data, position)
        if item[0] != b"PK\x01\x02":
            raise ValueError("Expected a central directory member")
        name_len, extra_len, comment_len = item[10:13]
        name = data[position + 46:position + 46 + name_len].decode("utf8")
        if name in entries:
            raise ValueError("Duplicate ZIP member")
        entries[name] = (item[-1], item[8], item[9], item[4], item[7])
        position += 46 + name_len + extra_len + comment_len
    if position != size:
        raise ValueError("Central directory byte count disagrees")

    def read_member(name):
        offset, compressed, plain, method, crc = entries[name]
        if compressed > 1_000_000 or plain > 1_000_000 or method not in (0, 8):
            raise ValueError("Member is not a bounded supported metadata item")
        header = struct.unpack("<4s5H3I2H", window(offset, offset + 29))
        if header[0] != b"PK\x03\x04" or header[3] != method:
            raise ValueError("Local member differs from the central ZIP index")
        if compressed:
            start = offset + 30 + sum(header[-2:])
            packed = window(start, start + compressed - 1)
            raw = zlib.decompress(packed, -15) if method == 8 else packed
        else:
            raw = b""
        if len(raw) != plain or zlib.crc32(raw) != crc:
            raise ValueError("Camera archive CRC disagrees")
        return raw

    return entries, read_member, receipts


def catalogue():
    date = "2025-11-22"
    criteria = " and ".join(("Collection/Name eq 'SENTINEL-1'", "contains(Name,'_IW_')",
                             f"ContentDate/Start ge {date}T00:00:00.000Z",
                             f"ContentDate/Start lt {date}T23:59:59.999Z",
                             f"OData.CSC.Intersects(area=geography'SRID=4326;{ROI.wkt}')"))
    result, receipt = get_json(CATALOGUE, params={"$filter": criteria, "$top": 100,
                                                 "$select": "Id,Name,ContentDate,GeoFootprint"})
    if result.get("@odata.nextLink"):
        raise ValueError("The day result was truncated")
    rows = [e for e in result["value"] if "_RAW_" in e["Name"]]
    primary, = [e for e in rows if e["Name"] == RAW + ".SAFE"]
    return primary, {"receipt": receipt, "matches_all_product_levels": len(result["value"]),
                     "raw": {e["Name"]: e["ContentDate"] for e in rows}}


def summarize_frames(primary):
    start = utc(primary["ContentDate"]["Start"])
    end = utc(primary["ContentDate"]["End"])
    raw = shape(primary["GeoFootprint"])
    if not raw.is_valid or ROI.intersection(raw).area <= 0:
        raise ValueError("Official RAW polygon unavailable")
    entries, read, receipts = camera_index()
    metadata = read("metadata.csv")
    rows = list(csv.DictReader(StringIO(metadata.decode("utf-8-sig"))))
    report = {}
    unique_vessel_keys = set()
    for camera in CAMERAS:
        images = {}
        for name in entries:
            match = IMAGE.fullmatch(name)
            if match is not None and match[1] == camera:
                images[int(match[2])] = name
        dt = {stamp: datetime.fromtimestamp(stamp, tz=timezone.utc) for stamp in images}
        strict = {stamp for stamp, time in dt.items() if start <= time <= end}
        padded = {stamp for stamp, time in dt.items()
                  if start - timedelta(seconds=180) <= time <= end + timedelta(seconds=180)}
        rows_strict = [r for r in rows if r["camera"] == camera and int(r["unix_timestamp_img"]) in strict]
        keys = {r["MMSI"] for r in rows_strict if r["MMSI"]}
        unique_vessel_keys.update(keys)
        labelled = {}
        timing = {}
        for stamp in sorted(strict):
            label = f"{camera}/labels/{stamp}.txt"
            content = read(label)
            boxes = [line.split() for line in content.splitlines() if line.strip()]
            if any(len(row) != 5 for row in boxes):
                raise ValueError("Expected a YOLO class and four box coordinates")
            labelled[timestamp(stamp)] = len(boxes)
            timing[timestamp(stamp)] = sha256(content).hexdigest()
        positions = [Point(float(r["Longitude"]), float(r["Latitude"])) for r in rows_strict
                     if r["Longitude"] and r["Latitude"]]
        report[camera] = dict(total_jpg=len(images), first=timestamp(min(images)),
                              last=timestamp(max(images)), padded_frames=len(padded),
                              strict_frames=len(strict), strict_boxes_per_frame=labelled,
                              label_sha256_per_frame=timing, metadata_rows_strict=len(rows_strict),
                              strict_AIS_keys=len(keys), represented_AIS_positions=len(positions),
                              positions_in_raw_geometry=sum(raw.covers(p) for p in positions),
                              strict_ais_time_delta_s=sorted({int(r["time_diff"]) for r in rows_strict}),
                              source_view_footprint_values=sorted({r["view_footprint"] for r in rows_strict}))
    return dict(members_total=len(entries), source_csv_rows=len(rows), strict_combined_AIS_keys=len(unique_vessel_keys),
                cameras=report, bytes_received=sum(x["bytes"] for x in receipts),
                range_receipts=receipts, raw_and_optical_visibility_area_verified_km2=0)


def radar_access(primary):
    base = CATALOGUE + f"({primary['Id']})"
    path = base + f"/Nodes({primary['Name']})"
    tree, listing = get_json(path + "/Nodes")
    dat_nodes = sorted(n["Id"] for n in tree["result"] if n["Id"].endswith(".dat"))
    if len(dat_nodes) != 6:
        raise ValueError("VV/VH data + metadata files were not observed")
    partner, asf_meta = get_json(ASF_CMR, params={"provider": "ASF",
                                                "producer_granule_id": RAW, "page_size": 8})
    links = {l["href"] for e in partner["feed"]["entry"] for l in e["links"]
             if l.get("href", "").startswith("https://datapool.asf.alaska.edu/RAW/")
             and l["href"].endswith(RAW + ".zip")}
    asf_url, = links
    urls = {f"CDSE_{PurePosixPath(name).stem}": path + f"/Nodes({name})/$value"
            for name in dat_nodes}
    urls.update(CDSE_zip=base + "/$zip", ASF_RAW_product=asf_url)

    def probe(pair):
        key, url = pair
        _, result = fetch(url, 0, range_header="bytes=0-0", inspect_only=True)
        return key, result

    with ThreadPoolExecutor(max_workers=8) as pool:
        transport = dict(pool.map(probe, urls.items()))
    tags = "s1a-iw-raw-s-{pol}-20251122t165311-20251122t165343-061993-07c123.zarr"
    bucket = {}
    for pol in ("vv", "vh"):
        contents, receipt = get_json(RF_BUCKET + "/" + tags.format(pol=pol))
        bucket[pol] = {"entries": len(contents), "receipt": receipt}
    return dict(cdse_listing=listing, cdse_dat_nodes=len(dat_nodes), asf_metadata=asf_meta,
                asf_records=len(partner["feed"]["entry"]), requests=transport, rfinject=bucket)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    raw, raw_catalog = catalogue()
    with ThreadPoolExecutor(max_workers=2) as pool:
        cameras = pool.submit(summarize_frames, raw)
        access = pool.submit(radar_access, raw)
        report = {"public_raw_name": raw["Name"], "public_raw_clock": raw["ContentDate"],
                  "cdse_catalog": raw_catalog, "camera": cameras.result(), "radar_access": access.result(),
                  "scored_independent_surface_km2": 0}
    args.receipt.write_bytes((json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps({"camera": report["camera"]["cameras"], "RAW_requests": report["radar_access"]["requests"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
