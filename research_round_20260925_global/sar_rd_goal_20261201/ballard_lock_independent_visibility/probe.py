"""Check small anonymous candidate NOAA AIS objects and public canal observation timing."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
STAC_TIME = "2026-11-30T02:01:35.543531+00:00"
AZURE = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/"
ZIP = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/"
START = ("ais2026/ais-2026-11-30.parquet", "ais2026/ais-2026-11-29.parquet",
         "ais2026/ais-2026-11-01.parquet", "ais2024/ais-2024-10-01.parquet",
         "aistrack/ais-track-2026-11.parquet")
OBJECTS = {path: AZURE + path for path in START}
OBJECTS.update({path: ZIP + path for path in ("2026/AIS_2026_11_30.zip", "2024/AIS_2024_10_01.zip")})
OFFICIAL_INDEX = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/index.html"
PAGES = {"camera_counts": "https://lockpush.app/cameras",
         "camera_provider_curated": "https://www.sbmc.com/interesting-traffic/",
         "camera_development": "https://lockviewlive.com/"}
TAGS = { "camera_counts": (b"Counting stopped on 4 September 2026", b"daylight-only"),
         "camera_provider_curated": (b"November 29, 2026", b"Nov 29, 2026"),
         "camera_development": (b"Once operational",)}


def probe(name_url, ranges=True):
    name, url = name_url
    headers = {"User-Agent": "Public-science reproducibility probe", "Accept-Encoding": "identity"}
    if ranges:
        headers["Range"] = "bytes=0-7"
    try:
        with urlopen(Request(url, headers=headers), timeout=16) as response:
            status, response_headers = response.status, response.headers
            limit = 9 if ranges else 768 * 1024
            payload = response.read(limit)
            size = len(payload)
            content_range = response_headers.get("Content-Range")
            r = {"status": status, "url": url, "received_bytes": size, "content_range": content_range}
            if ranges:
                r["file_signature"] = (
                    "PAR1" if payload.startswith(b"PAR1") else
                    "ZIP" if payload.startswith(b"PK") else
                    "ZSTD" if payload.startswith(bytes.fromhex("28b52ffd")) else None)
            else:
                r["sha256"] = sha256(payload).hexdigest()
                r["text_marker_present"] = {tag.decode(): tag.lower() in payload.lower() for tag in TAGS[name]}
                r["complete_under_cap"] = size < limit
            return name, r
    except HTTPError as error:
        return name, {"url": url, "status": error.code, "received_bytes": 0, "content_range": None}
    except (URLError, TimeoutError) as error:
        return name, {"url": url, "status": None, "received_bytes": 0, "outcome": type(error).__name__}


def official_csv_catalogue():
    with urlopen(Request(OFFICIAL_INDEX, headers={"User-Agent": "Public scientific data query"}), timeout=25) as response:
        if response.status != 200:
            raise ValueError("Official 2026 catalogue unavailable")
        page = response.read(500000)
    names = sorted(set(re.findall(rb'href="(ais-2026-[0-9]{2}-[0-9]{2}\.csv\.zst)"', page)))
    if not names or len(page) == 500000:
        raise ValueError("Incomplete official daily index")
    target = "ais-2026-11-30.csv.zst"
    daily = {name: urljoin(OFFICIAL_INDEX, name) for name in (names[-1].decode(), target)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        probes = dict(pool.map(probe, daily.items()))
    return {"url": OFFICIAL_INDEX, "read_bytes": len(page), "sha256": sha256(page).hexdigest(),
            "unique_days": len(names), "first": names[0].decode(), "last": names[-1].decode(),
            "target_listed": target.encode() in names, "range_probes": probes}


def main():
    time = datetime.fromisoformat(STAC_TIME)
    local = time.astimezone(timezone(timedelta(hours=-8), "PST"))
    with ThreadPoolExecutor(max_workers=7) as pool:
        objects = dict(pool.map(probe, OBJECTS.items()))
        pages = dict(pool.map(lambda row: probe(row, ranges=False), PAGES.items()))
    observed = {"official_2026_daily_index": official_csv_catalogue(), "other_public_ais_object_probes": objects, "camera_source_pages": pages,
                "target_focused_burst_begin_utc": time.isoformat(), "target_local_standard_time": local.isoformat(),
                "Seattle_calendar_sunset_local": "16:20", "Seattle_calendar_end_civil_twilight_local": "16:55",
                "raw_echo_bytes": 0, "verified_camera_frames": 0, "ais_position_records_read": 0,
                "formally_scorable_water_km2": 0}
    (HERE / "receipt.json").write_text(json.dumps(observed, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
