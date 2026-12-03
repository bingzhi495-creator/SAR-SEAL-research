"""Inspect official NOAA full-population AIS access using bounded metadata ranges only."""
import argparse
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import pyarrow.parquet as parquet
import requests

POINTS = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_08_11.zip"
POINTS_MIRROR = POINTS.replace("coast.noaa.gov", "chs.coast.noaa.gov")
TRACKS = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/aistrack/ais-track-2024-08.parquet"
FOOTER_CAP = 1_048_576


def probe(url):
    with requests.get(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                      stream=True, allow_redirects=False, timeout=(6, 15)) as r:
        content_range = r.headers.get("Content-Range", "")
        if r.status_code != 206 or not content_range.startswith("bytes 0-0/"):
            raise ValueError(f"Official range probe gave HTTP {r.status_code}")
        return int(content_range.split("/")[-1]), r.headers.get("ETag")


def fetch(url, start, stop, size, etag):
    headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
    if etag:
        headers["If-Match"] = etag
    expected_length = stop - start + 1
    with requests.get(url, headers=headers, stream=True, allow_redirects=False, timeout=(6,15)) as r:
        expect = f"bytes {start}-{stop}/{size}"
        if (r.status_code != 206 or r.headers.get("Content-Range") != expect
                or int(r.headers.get("Content-Length", 0)) != expected_length or r.headers.get("ETag") != etag):
            raise ValueError(f"Unverified range HTTP {r.status_code}")
        body = bytearray()
        for chunk in r.iter_content(chunk_size=32_768):
            if len(body)+len(chunk)>expected_length:
                raise ValueError("Oversized response")
            body.extend(chunk)
        if len(body) != expected_length:
            raise ValueError("Truncated response")
    return bytes(body)


def point_archive(url):
    size, etag = probe(url)
    count = min(size, 65536)
    tail = fetch(url, size-count, size-1, size, etag)
    with ZipFile(io.BytesIO(tail)) as z:
        csv = [f for f in z.infolist() if not f.is_dir() and f.filename.lower().endswith(".csv")]
        if len(csv) != 1:
            raise ValueError("The daily NOAA index did not identify exactly one position CSV")
        f = csv[0]
        return {"url": url, "object_bytes":size, "etag":etag, "central_directory_bytes_read":count,
                "member_name":Path(f.filename).name, "member_compressed_bytes":f.compress_size,
                "member_uncompressed_bytes":f.file_size, "member_compression_type":f.compress_type,
                "member_crc32":f"{f.CRC:08x}", "report_rows_read":0}


def track_metadata():
    size, etag=probe(TRACKS)
    suffix=fetch(TRACKS,size-8,size-1,size,etag)
    if suffix[-4:] != b"PAR1":
        raise ValueError("The monthly data did not have a plain Parquet footer")
    meta_count=struct.unpack("<I",suffix[:4])[0]
    if not 0<meta_count<=FOOTER_CAP:
        return {"url":TRACKS, "object_bytes":size, "etag":etag, "footer_bytes":meta_count,
                "footer_above_cap":True, "row_groups_read":0}
    strip=fetch(TRACKS,size-8-meta_count,size-9,size,etag)
    md=parquet.read_metadata(io.BytesIO(b"PAR1"+strip+suffix))
    arrow=md.schema.to_arrow_schema()
    keys={key.decode() for key in (md.metadata or {})}
    geo=json.loads(md.metadata[b"geo"]) if "geo" in keys else {}
    return {"url":TRACKS, "object_bytes":size, "etag":etag, "footer_bytes":meta_count,
            "row_count":md.num_rows, "row_group_count":md.num_row_groups,
            "columns":{field.name:str(field.type) for field in arrow},
            "geometry_types": {k: v.get("geometry_types") for k,v in geo.get("columns",{}).items()},
            "metadata_keys":sorted(keys), "row_groups_read":0}


def all_points():
    failures = []
    for url in (POINTS, POINTS_MIRROR):
        try:
            details = point_archive(url)
        except (ValueError, OSError, requests.RequestException) as exc:
            failures.append({"url": url, "error": type(exc).__name__})
        else:
            return {**details, "other_incomplete_attempts": failures}
    return {"attempts": failures, "report_rows_read": 0}


def audit():
    parts={}
    for label, fun in (("national_daily_points", all_points), ("monthly_tracks", track_metadata)):
        try:
            parts[label]=fun()
        except (ValueError,OSError,requests.RequestException) as exc:
            parts[label]={"terminal_error":type(exc).__name__,"detail":str(exc)[:180]}
    return {**parts,"measurements_or_vessel_rows_materialized":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=audit()
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(json.dumps(result,ensure_ascii=False))
