"""Verify a bounded public Houston AIS and Sentinel-1 catalogue pairing."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
import re

import requests
from shapely.geometry import Point, box, shape
import zstandard


RAW = "S1A_IW_RAW__0SDV_20250102T001849_20250102T001922_057258_070B29_056F"
RAW_ID = "9f8e6030-2ccd-4354-a634-29890faf92c9"
SLC_ID = "f6b6a27d-eeee-4f08-81ca-1a6f7aea09d9"
CAT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-02.csv.zst"
PREFIX = 4 * 1024 * 1024
BOUNDS = (-95.325, 29.250, -94.700, 29.800)
TIMEOUT = 25


def time(text):
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp


def json_get(session, url, **params):
    response = session.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def catalogue(session):
    asf = json_get(session, ASF, granule_list=RAW, processingLevel="RAW", output="geojson")["features"]
    assert len(asf) == 1
    raw, slc = (json_get(session, f"{CAT}({key})") for key in (RAW_ID, SLC_ID))
    assert raw["Name"] == RAW + ".SAFE" and raw["Online"] and slc["Online"]
    assert "_057258_070B29_" in slc["Name"]
    domain = box(*BOUNDS).intersection(shape(asf[0]["geometry"])).intersection(shape(slc["GeoFootprint"]))
    assert domain.is_valid and not domain.is_empty
    return raw, slc, domain


def interval(product):
    dates = product["ContentDate"]
    return time(dates["Start"]), time(dates["End"])


def civilian(value):
    if value == 30:
        return "fishing"
    if value in (31, 32, 52):
        return "tow"
    if 60 <= value <= 69:
        return "passenger"
    if 70 <= value <= 79:
        return "cargo"
    if 80 <= value <= 89:
        return "tanker"
    return None


def complete_lines(response):
    decoder = zstandard.ZstdDecompressor().decompressobj()
    remainder = b""
    transferred = 0
    for chunk in response.iter_content(1024 * 1024):
        transferred += len(chunk)
        assert transferred <= PREFIX
        lines = (remainder + decoder.decompress(chunk)).split(b"\n")
        remainder = lines.pop()
        yield from (line.decode("utf-8-sig") for line in lines)
    assert transferred == PREFIX


def ais_summary(session, domain, raw_times, slc_times):
    middle = raw_times[0] + (raw_times[1] - raw_times[0]) / 2
    lower, upper = (middle + timedelta(seconds=delta) for delta in (-180, 180))
    rows = nationwide = inside = 0
    seen = defaultdict(list)
    with session.get(AIS, params={"prefix_bytes": PREFIX}, stream=True, timeout=TIMEOUT,
                      headers={"Range": f"bytes=0-{PREFIX - 1}", "Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        content = re.fullmatch(rf"bytes 0-{PREFIX - 1}/([0-9]+)", response.headers["Content-Range"])
        assert response.status_code == 206 and content
        for row in csv.DictReader(complete_lines(response)):
            rows += 1
            stamp = time(row["base_date_time"])
            if not lower <= stamp <= upper:
                continue
            nationwide += 1
            if not domain.covers(Point(float(row["longitude"]), float(row["latitude"]))):
                continue
            inside += 1
            code = civilian(int(row["vessel_type"] or 0))
            seen[row["mmsi"]].append((stamp, code))
    direct = {"raw": Counter(), "slc": Counter()}
    bracket = dict.fromkeys((30, 60, 120), 0)
    for points in seen.values():
        kinds = {kind for _, kind in points}
        if len(kinds) != 1 or None in kinds:
            continue
        kind, = kinds
        stamps = {stamp for stamp, _ in points}
        for name, limits in (("raw", raw_times), ("slc", slc_times)):
            if any(limits[0] <= stamp <= limits[1] for stamp in stamps):
                direct[name][kind] += 1
        for width in bracket:
            tolerance = timedelta(seconds=width)
            if any(middle - tolerance <= stamp <= middle for stamp in stamps):
                if any(middle <= stamp <= middle + tolerance for stamp in stamps):
                    if len({stamp for stamp in stamps if abs(stamp - middle) <= tolerance}) >= 2:
                        bracket[width] += 1
    return dict(http_status=206, prefix_bytes=PREFIX, source_bytes=int(content[1]), complete_rows=rows,
                time_rows_nationwide=nationwide, time_rows_in_catalogue_overlap=inside,
                selected_civilian_direct={name: dict(total=sum(values.values()), by_type=dict(values))
                                          for name, values in direct.items()},
                selected_civilian_bracketed=bracket)


def anonymous_access(session):
    urls = {
        "asf": f"https://datapool.asf.alaska.edu/RAW/SA/{RAW}.zip",
        "cdse": f"https://download.dataspace.copernicus.eu/odata/v1/Products({RAW_ID})/$value",
    }
    statuses = {}
    for key, url in urls.items():
        with session.get(url, stream=True, headers={"Range": "bytes=0-127"}, timeout=TIMEOUT) as response:
            statuses[key] = [item.status_code for item in response.history] + [response.status_code]
    return statuses


if __name__ == "__main__":
    with requests.Session() as session:
        session.trust_env = False
        raw, slc, domain = catalogue(session)
        ais = ais_summary(session, domain, interval(raw), interval(slc))
        access = anonymous_access(session)
    print(json.dumps(dict(raw=raw["Name"], slc=slc["Name"], raw_online=raw["Online"],
                          raw_time=raw["ContentDate"], slc_time=slc["ContentDate"], ais=ais,
                          anonymous_raw_download_statuses=access,
                          burst_domain_verified=False, formal_confirmation_scored=False),
                     indent=2, sort_keys=True))
