"""Reproduce bounded public AIS format references and Göteborg frame-clock evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import requests

DAY = "2026-09-06"
ARCHIVE = f"https://archive.org/download/trafikkamerarkivet-{DAY}/"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
NBS = "https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/09/06/IW/"
ESA_TEST_SOURCE = "https://raw.githubusercontent.com/esa/sentinel1-ais-processor/main/README.md"
ESA_PRODUCT_SOURCE = "https://sentiwiki.copernicus.eu/web/s1-products"
ESA_ACCESS_SOURCE = "https://forum.dataspace.copernicus.eu/t/availability-of-sentinel-1-ais-data/4798.json"
RAW_NAMES = (
    "S1D_IW_RAW__0SDV_20260906T170105_20260906T170137_004460_00844F_06E7",
    "S1D_IW_RAW__0SDV_20260906T170130_20260906T170202_004460_00844F_5D32",
)
MANUAL_WATERMARKS = (
    ("16:11:57", "19:02:57"),
    ("16:22:58", "19:12:57"),
    ("16:11:58", "19:01:58"),
    ("16:11:58", "19:02:58"),
)


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def bounded(url, maximum, params=None, use_range=False, required=200):
    headers = {"Accept-Encoding": "identity", "Accept": "*/*"}
    if use_range:
        headers["Range"] = f"bytes=0-{maximum-1}"
    with requests.get(url, params=params, headers=headers, timeout=(6, 12), stream=True) as r:
        assert r.status_code == required, (r.status_code, r.url)
        data = r.raw.read(maximum + 1, decode_content=True)
        assert len(data) <= maximum
        receipt = {"url": r.url, "status": r.status_code, "bytes": len(data),
                   "sha256": sha256(data).hexdigest()}
        if use_range:
            receipt["content_range"] = r.headers["Content-Range"]
            match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", receipt["content_range"])
            assert match and int(match[1]) + 1 == len(data)
    return data, receipt


def clip(number, station, ffmpeg):
    video, access = bounded(ARCHIVE + station["video"], 262_144, use_range=True, required=206)
    assert access["bytes"] == int(access["content_range"].split("/")[-1])
    assert video[4:8] == b"ftyp"
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-vf", "scale=480:-2", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        input=video, check=True, capture_output=True, timeout=15,
    )
    frame_size = 480 * 270 * 3
    assert len(result.stdout) == 2 * frame_size and station["antal_rutor"] == 2
    image_hashes = [sha256(result.stdout[i*frame_size:(i+1)*frame_size]).hexdigest()
                    for i in range(2)]
    clock_times = [stamp(f"{DAY}T{time}+02:00").astimezone(stamp(f"{DAY}T00:00:00Z").tzinfo)
                   for time in MANUAL_WATERMARKS[number]]
    log_times = [stamp(station[key]) for key in ("forsta", "sista")]
    return {
        "camera_public_identifier": station["video"].removesuffix("-12.mp4"),
        "decoded_frames": len(image_hashes),
        "decoded_frame_hashes": image_hashes,
        "manual_watermark_cest": list(MANUAL_WATERMARKS[number]),
        "watermark_utc_assuming_cest": [t.isoformat() for t in clock_times],
        "index_reported_photo_time_utc": [t.isoformat() for t in log_times],
        "watermark_minus_index_s": [(a-b).total_seconds() for a, b in zip(clock_times, log_times)],
        "access": access,
    }


def archives():
    index, request = bounded(ARCHIVE + "index-12.json", 300_000)
    index = json.loads(index)
    assert index["dygn"] == DAY and index["period"] == 12
    return index, request


def catalogue():
    asf_query = {"short_name": "SENTINEL-1_BURSTS", "point": "11.902,57.691",
                 "temporal": f"{DAY}T17:00:30Z,{DAY}T17:02:30Z", "page_size": 30}
    cdse_query = {
        "$filter": (f"ContentDate/Start ge {DAY}T17:01:24Z and "
                    f"ContentDate/Start le {DAY}T17:01:34Z and "
                    "OData.CSC.Intersects(area=geography'SRID=4326;POINT(11.902 57.691)')"),
        "$top": 20, "$select": "Id,Name,ContentDate,ParentProductName",
    }
    asf, asf_access = bounded(ASF, 50_000, asf_query)
    cdse, cdse_access = bounded(CDSE, 20_000, cdse_query)
    aa = json.loads(asf)["feed"]["entry"]
    cc = json.loads(cdse)["value"]
    assert len(aa) == len(cc) == 2
    assert all("092701" in g["title"] for g in aa)
    assert all("092701" in g["Name"] and "S1D_" in g["ParentProductName"] for g in cc)
    asf_rows = [{key: g[key] for key in ("id", "title", "time_start", "time_end")} for g in aa]
    return {"asf": asf_rows, "cdse": cc, "read": [asf_access, cdse_access]}


def raw_preview(stem):
    preview, result = bounded(NBS + stem + ".zip", 32, use_range=True, required=206)
    assert len(preview) == 32 and preview[:4] == b"PK\x03\x04"
    return result


def esa_text_evidence():
    doc, src = bounded(ESA_TEST_SOURCE, 40_000)
    text = doc.decode()
    assert "two simulated AIS datasets" in text
    assert "No detection are expected" in text
    return {
        "simulated_samples": 2,
        "public_raw_processor_documentation": src,
        "real_ais_access": {
            "product_description": ESA_PRODUCT_SOURCE,
            "official_support_statement": ESA_ACCESS_SOURCE.removesuffix(".json"),
            "real_AISAUX_or_AI_RAW_science_bytes": 0,
        },
    }


def interval_gap(times, start, end):
    return min(max((start - t).total_seconds(), (t - end).total_seconds(), 0) for t in times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=8) as pool:
        burst_job = pool.submit(catalogue)
        raw_jobs = [pool.submit(raw_preview, name) for name in RAW_NAMES]
        science = pool.submit(esa_text_evidence)
        index, index_access = archives()
        shots = [
            pool.submit(clip, n, index["kameror"][f"SE_STA_CAMERA_Orion_450005{n}"], args.ffmpeg)
            for n in range(4)
        ]
    rows = [future.result() for future in shots]
    burst = burst_job.result()
    envelopes = {
        "asf": tuple(stamp(burst["asf"][0][key]) for key in ("time_start", "time_end")),
        "cdse": tuple(stamp(burst["cdse"][0]["ContentDate"][key]) for key in ("Start", "End")),
    }
    for row in rows:
        for clock in ("index_reported_photo_time_utc", "watermark_utc_assuming_cest"):
            times = [stamp(v) for v in row[clock]]
            row[f"{clock}_interval_gap_s"] = {
                name: round(interval_gap(times, *interval), 6) for name, interval in envelopes.items()
            }
    result = {
        "date": DAY,
        "photo_index": index_access,
        "index_camera_count": len(index["kameror"]),
        "clipped_study_cameras": rows,
        "burst_catalogue": burst,
        "raw_zip_signatures": [future.result() for future in raw_jobs],
        "ais_source_classification": science.result(),
        "actual_waveform_bytes": 0,
        "formal_scoring_area_km2": 0,
        "retained_media": 0,
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
