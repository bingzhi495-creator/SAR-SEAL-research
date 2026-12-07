"""Anonymous, bounded validation of the official Italian MNSW port-call API."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import requests
import yaml

BASE = "https://www.mnsw.gov.it"
DOC = BASE + "/arrivals_departures/dist/files/openapi.zip"
PATH = "/arrivals_departures-api/v1/"
PORT = "ITRAN"
TARGET = date(2022, 10, 6)
CAP = 262_144


def read(url, query=None):
    headers = {"Accept-Language": "it-IT,it;q=0.9,en;q=0.7", "Accept-Encoding": "identity"}
    with requests.Session() as session:
        with session.get(url, params=query, headers=headers, stream=True,
                         timeout=(6, 12)) as response:
            body = response.raw.read(CAP + 1, decode_content=True)
            if len(body) > CAP:
                raise ValueError("Public API response exceeds the registered cap")
            meta = {"url": response.url, "status": response.status_code,
                    "bytes": len(body), "sha256": sha256(body).hexdigest()}
            return body, meta


def specification():
    body, meta = read(DOC)
    if meta["status"] != 200:
        raise ValueError("Official developer documentation unavailable")
    with zipfile.ZipFile(BytesIO(body)) as archive:
        member = archive.getinfo("openapi.yaml")
        if member.file_size > CAP:
            raise ValueError("Official specification exceeds document cap")
        spec = yaml.safe_load(archive.read(member))
    meta["title"] = spec["info"]["title"]
    meta["version"] = spec["info"]["version"]
    meta["yaml_bytes"] = member.file_size
    descriptions = {}
    for direction in ("arrivals", "departures"):
        op = spec["paths"][PATH + direction]["get"]
        params = {row["name"]: row.get("description") for row in op["parameters"]}
        assert "minus one day" in params["startDate"] and "plus 7 days" in params["endDate"]
        descriptions[direction] = sorted(params)
    meta["parameters_by_operation"] = descriptions
    meta["documented_min_start_offset_days"] = -1
    meta["documented_max_end_offset_days"] = 7
    return meta


def request_case(case):
    direction, start, end = case
    arrival = direction == "arrivals"
    query = {"arrivalPort" if arrival else "departurePort": PORT, "startDate": str(start)}
    if end:
        query["endDate"] = str(end)
    body, meta = read(BASE + PATH + direction, query)
    meta.update(direction=direction, start_date=str(start), end_date=str(end) if end else None)
    if meta["status"] != 200:
        return meta
    response = json.loads(body)
    rows = response["content"]
    code, other_code = (("ata", "eta") if arrival else ("atd", "etd"))
    actual = [row for row in rows if row.get(code)]
    times = [datetime.fromisoformat(row[code].replace("Z", "+00:00")) for row in actual]
    status_counts = {status: sum(row.get("status") == status for row in rows)
                     for status in sorted({row["status"] for row in rows})}
    meta.update(records=len(rows), estimated_count=sum(bool(row.get(other_code)) for row in rows),
                actual_count=len(actual), named_berth_count=sum(bool(row.get("berth")) for row in rows),
                actual_with_named_berth=sum(bool(row.get("berth")) for row in actual),
                actual_nonzero_seconds_count=sum(bool(t.second or t.microsecond) for t in times),
                actual_non_utc_count=sum(t.utcoffset() != timedelta(0) for t in times),
                field_names=sorted({field for row in rows for field in row}),
                statuses=status_counts, last_update=response.get("lastUpdate"))
    return meta


def main():
    cli = ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--today", type=date.fromisoformat, default=datetime.now(timezone.utc).date())
    args = cli.parse_args()
    offsets = [-2, -1, 0, 1, 2]
    cases = [(d, args.today + timedelta(days=i), None)
             for d in ("arrivals", "departures") for i in offsets]
    yesterday = args.today - timedelta(days=1)
    for direction in ("arrivals", "departures"):
        cases.append((direction, TARGET, None))
        for n in (0, 1, 2, 7, 8):
            cases.append((direction, yesterday, args.today + timedelta(days=n)))
    with ThreadPoolExecutor(max_workers=6) as pool:
        doc = pool.submit(specification)
        outcomes = list(pool.map(request_case, cases))
    receipt = {"public_port_code": PORT, "probe_date_utc": str(args.today),
               "official_specification": doc.result(), "requests": outcomes,
               "new_2022_actual_events": 0, "new_independently_scoreable_km2": 0}
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
