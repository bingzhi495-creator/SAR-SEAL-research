"""Bounded public GPS epoch and Sentinel-1 L0 catalogue audit at Pohang."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import zipfile
import zlib

import requests

AWS = "https://pohang-canal-dataset.s3.us-west-2.amazonaws.com/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
RF = "https://huggingface.co/datasets/RFInject/v1/resolve/main/RFInject.csv"
BOX = (129.355, 36.008, 129.419, 36.068)
HOUR_LIMIT = 20
ZIP_TAIL = 8192
ZIP_CAP = 420_000
GPS_MEMBER = "navigation/gps.txt"


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc)


def parse_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def bounded(url, maximum, params=None, byte_range=None):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    with requests.get(url, params=params, headers=headers, stream=True, timeout=(6, 12)) as r:
        required = 206 if byte_range else 200
        if r.status_code != required:
            raise ValueError(f"HTTP {r.status_code} for {r.url}")
        payload = r.raw.read(maximum + 1, decode_content=True)
        assert len(payload) <= maximum
        receipt = {
            "url": r.url, "status": r.status_code, "bytes": len(payload),
            "sha256": sha256(payload).hexdigest(),
        }
        if byte_range:
            receipt["content_range"] = r.headers["Content-Range"]
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", receipt["content_range"])
            assert match and int(match[2]) - int(match[1]) + 1 == len(payload)
            if byte_range.startswith("bytes=-"):
                suffix = int(byte_range[7:])
                assert len(payload) == suffix and int(match[2]) + 1 == int(match[3])
            else:
                assert byte_range == f"bytes={match[1]}-{match[2]}"
        return payload, receipt


def circles(seconds):
    return (seconds + 43200) % 86400 - 43200


def navigation(tag):
    url = f"{AWS}{tag}/navigation.zip"
    tail, tail_receipt = bounded(url, ZIP_TAIL, byte_range=f"bytes=-{ZIP_TAIL}")
    offset = int(tail_receipt["content_range"].split(" ")[1].split("-")[0])
    info = zipfile.ZipFile(BytesIO(tail)).getinfo(GPS_MEMBER)
    assert 0 < info.compress_size < ZIP_CAP and 0 < info.file_size < 2_000_000
    start = info.header_offset + offset
    header, header_receipt = bounded(url, 30, byte_range=f"bytes={start}-{start+29}")
    magic, _, _, compression, _, _, _, _, _, name_size, extra_size = struct.unpack("<4s5H3I2H", header)
    assert magic == b"PK\x03\x04" and compression == zipfile.ZIP_DEFLATED
    body_start = start + 30
    body_end = body_start + name_size + extra_size + info.compress_size - 1
    payload, content_receipt = bounded(url, ZIP_CAP, byte_range=f"bytes={body_start}-{body_end}")
    assert payload[:name_size].decode() == GPS_MEMBER
    data = zlib.decompress(payload[name_size+extra_size:], -15)
    assert (len(data), zlib.crc32(data)) == (info.file_size, info.CRC)
    epochs = []
    clock_diffs = []
    for line in data.splitlines():
        fields = line.split(b"\t")
        if len(fields) < 5 or not fields[1]:
            continue
        epoch = float(fields[0])
        nmea = float(fields[1])
        nmea_seconds = int(nmea / 10000) * 3600 + int(nmea / 100) % 100 * 60 + nmea % 100
        epochs.append(epoch)
        clock_diffs.append(circles(epoch % 86400 - nmea_seconds))
    assert len(epochs) > 100 and epochs == sorted(epochs)
    return {
        "tag": tag, "gps_rows": len(epochs), "epoch_start_utc": utc(epochs[0]).isoformat(),
        "epoch_end_utc": utc(epochs[-1]).isoformat(),
        "duration_s": round(epochs[-1] - epochs[0], 6),
        "posix_minus_nmea_clock_s": [round(min(clock_diffs), 6), round(max(clock_diffs), 6)],
        "gps_crc32": f"{info.CRC:08x}", "reads": [tail_receipt, header_receipt, content_receipt],
    }


def parse_catalogue(result):
    return sorted(result, key=lambda item: item["start"])


def official(nav):
    start, end = map(parse_utc, (nav["epoch_start_utc"], nav["epoch_end_utc"]))
    lower = start - timedelta(hours=HOUR_LIMIT)
    upper = end + timedelta(hours=HOUR_LIMIT)
    def dt(value):
        return value.isoformat(timespec="seconds").replace("+00:00", "Z")
    w, s, e, n = BOX
    box_filter = f"{w} {s},{e} {s},{e} {n},{w} {n},{w} {s}"
    cmr_query = {
        "collection_concept_id": "C1214470561-ASF", "page_size": 30,
        "temporal": f"{dt(lower)},{dt(upper)}", "bounding_box": ",".join(map(str, BOX)),
    }
    cdse_query = {
        "$filter": (
            f"ContentDate/Start ge {dt(lower)} and ContentDate/Start le {dt(upper)} "
            "and startswith(Name,'S1') and contains(Name,'_IW_RAW') and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({box_filter}))')"
        ),
        "$select": "Name,ContentDate", "$top": 30,
    }
    a, ar = bounded(CMR, 85_000, cmr_query)
    b, br = bounded(CDSE, 85_000, cdse_query)
    ca = json.loads(a)["feed"]["entry"]
    cb = json.loads(b)["value"]
    assert len(ca) < 30 and len(cb) < 30
    cmr = parse_catalogue([
        {"name": g["producer_granule_id"], "start": g["time_start"], "end": g["time_end"]}
        for g in ca
    ])
    cdse = parse_catalogue([
        {"name": g["Name"].removesuffix(".SAFE"), "start": g["ContentDate"]["Start"], "end": g["ContentDate"]["End"]}
        for g in cb
    ])
    assert {x["name"] for x in cmr} == {x["name"] for x in cdse}
    gaps = []
    for g in cdse:
        left, right = map(parse_utc, (g["start"], g["end"]))
        gaps.append(round(max((start - right).total_seconds(), (left - end).total_seconds(), 0), 6))
    return {
        "tag": nav["tag"], "search_margin_hours": HOUR_LIMIT, "asf": cmr, "cdse": cdse,
        "nearest_cdse_interval_gap_s": min(gaps) if gaps else None,
        "actual_content_read": False, "requests": [ar, br],
    }


def membership(products):
    """Membership only for exact catalogue names; no inferential footprint claims."""
    import csv
    raw, receipt = bounded(RF, 650_000)
    names = {row["Name"].removesuffix(".SAFE") for row in csv.DictReader(raw.decode("utf-8-sig").splitlines())}
    return {
        "unique_products": len(names), "same_product_names": sorted(products & names),
        "request": receipt,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        navigation_summary = list(pool.map(navigation, [f"pohang{i:02d}" for i in range(6)]))
        overlap_summary = list(pool.map(official, navigation_summary))
    memberships = membership({z["name"] for row in overlap_summary for z in row["cdse"]})
    result = {
        "study_area": "Pohang Canal civil trial", "search_bbox_wsen": BOX,
        "navigation": navigation_summary, "catalogues": overlap_summary,
        "rfinject_membership_for_named_matches": memberships,
        "simultaneous_raw_catalogue_hits": sum(row["nearest_cdse_interval_gap_s"] == 0 for row in overlap_summary),
        "formal_independent_area_km2": 0,
        "retained_geolocated_positions": 0,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
