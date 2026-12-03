"""Read only fixed 2024 AIS day members, counting matches in ordinary port scenes."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq
import requests
from urllib3.exceptions import ReadTimeoutError

from probe import PRODUCTS, aggregate, domain, item_url, shape, timestamp
import scan_coverage


RECORD = "https://zenodo.org/api/records/22169952"
ARCHIVE = RECORD + "/files/national_port_ais_2024.zip/content"
MEMBER_DAYS = {"2024-09-06", "2024-09-07", "2024-09-14", "2024-10-01", "2024-10-04", "2024-10-05", "2024-10-08"}


def read_day(archive, day):
    member = archive.getinfo(f"year={day[:4]}/month={day[5:7]}/pings_{day}.parquet")
    content = archive.read(member)
    frame = pq.read_table(BytesIO(content), columns=["mmsi", "timestamp", "lon", "lat", "vessel_type", "source_file"]).to_pandas()
    if set(frame.source_file) != {f"ais-{day}.csv.zst"}:
        raise ValueError("incorrect NOAA source-date member")
    details = {"source": f"ais-{day}.csv.zst", "member": member.filename,
               "rows": len(frame), "compressed_member_bytes": member.compress_size,
               "member_crc32": f"{member.CRC:08x}"}
    return frame, details


def summarize(session, stem, frame):
    url = item_url(stem)
    with session.get(url, stream=True, timeout=(8, 20),
                     headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        body = response.raw.read(30001)
    if len(body) > 30000:
        raise ValueError("unexpected STAC body length")
    product = json.loads(body)
    geo = shape(product["geometry"])
    keys = ("start_datetime", "datetime", "end_datetime")
    clock = {key: product["properties"][key] for key in keys}
    scope = (geo, *(timestamp(clock[key]) for key in keys))
    start, end, west, south, east, north = domain(scope)
    times = pd.to_datetime(frame.timestamp, utc=True)
    retained = times.between(start, end) & frame.lon.between(west, east) & frame.lat.between(south, north)
    rows = frame.loc[retained]
    results = aggregate(zip(rows.mmsi, times[retained], rows.lon, rows.lat, rows.vessel_type), scope)
    return {"product_id": stem, "stac": url, "clock": clock, "ais_query_rows": len(rows),
            "civilian_unique_counts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--day", choices=sorted(MEMBER_DAYS), action="append")
    args = parser.parse_args()
    s = requests.Session()
    s.trust_env = False
    with s.get(RECORD, stream=True, timeout=(8, 20)) as response:
        response.raise_for_status()
        record = json.loads(response.raw.read(200001, decode_content=True))
    archive_file, = (entry for entry in record["files"] if entry["key"] == "national_port_ais_2024.zip")
    scan_coverage.MAX_AIS_BYTES = 16 * 1024**2
    ranges = scan_coverage.RangedZip(s, ARCHIVE, archive_file["size"])
    cases = defaultdict(list)
    intended_days = set(args.day or MEMBER_DAYS)
    for port in ("Charleston", "Savannah"):
        for stem in PRODUCTS[port]:
            compact = stem.split("_")[-2][:8]
            day = f"{compact[:4]}-{compact[4:6]}-{compact[6:8]}"
            if day in intended_days:
                cases[day].append((port, stem))
    result = {"record": RECORD, "file": ARCHIVE, "archive_total_bytes": archive_file["size"],
              "archive_network_byte_cap": scan_coverage.MAX_AIS_BYTES,
              "provenance": "author cargo/tanker port subset derived from NOAA; no radar scoring",
              "days": {}}
    try:
        with ZipFile(ranges) as archive:
            for day, entries in sorted(cases.items()):
                result["active_day"] = day
                frame, info = read_day(archive, day)
                result["days"][day] = info
                info["scenes"] = []
                for port, stem in entries:
                    row = summarize(s, stem, frame)
                    row["region"] = port
                    info["scenes"].append(row)
                    print(port, day, row["ais_query_rows"], row["civilian_unique_counts"], flush=True)
    except (requests.RequestException, ReadTimeoutError) as exc:
        result["transport_stopped_on"] = result.get("active_day", "ZIP central directory")
        result["transport_error"] = type(exc).__name__
    result.pop("active_day", None)
    result["archive_network_bytes"] = ranges.body_bytes
    result["archive_range_requests"] = ranges.requests
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
