"""Reproduce bounded Danish AIS and official Gothenburg port-call aggregates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from urllib.parse import urlencode

import requests

TARGET = "2026-07-14T17:00:22Z"
FROM = "2026-07-14T15:00:00Z"
TO = "2026-07-14T17:30:00Z"
INNER_PORT = (10.12, 54.30, 10.18, 54.34)
TRACK_BASE = "https://ais.openwaters.io/v1/vessels"
PORT_BASE = "https://www.portofgothenburg.com/api-aad/web-backend/v1"
LONG_FERRIES = {
    "Stena Germanica": "266331000",
    "Stena Scandinavica": "266343000",
    "Color Fantasy": "257182000",
    "Color Magic": "259222000",
}
LOCAL = {
    "Gaarden": "211341930",
    "Duesternbrook": "211399920",
    "Wellingdorf": "211872380",
    "Dietrichsdorf": "218038370",
    "Friedrichsort (NL identifier)": "244923010",
    "Wik": "211865680",
    "Laboe": "218035310",
    "Schilksee (1986)": "211897000",
    "Schilksee (2026 NL identifier)": "244001992",
    "Schilksee (2026 DE identifier)": "211260120",
}
OTHER = {
    "Stadt Kiel": "211240870",
    "Littorina": "211214250",
    "Dat Fuerschipp": "218030480",
    "Thor Heyerdahl": "211232340",
    "Malizia Explorer": "228230700",
}
REQUEST_CAP = 250_000


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def get_json(url, params, headers=None):
    receipt = {"url": url + "?" + urlencode(params), "cap_bytes": REQUEST_CAP}
    with requests.get(url, params=params, headers=headers, stream=True, timeout=(7, 12)) as reply:
        receipt["http_status"] = reply.status_code
        if not reply.ok:
            return None, receipt
        payload = reply.raw.read(REQUEST_CAP + 1, decode_content=True)
        if len(payload) > REQUEST_CAP:
            raise ValueError("response over declared byte cap")
    receipt.update(bytes=len(payload), sha256=sha256(payload).hexdigest())
    return json.loads(payload), receipt


def distance_m(left, right):
    x, y = map(radians, left)
    u, v = map(radians, right)
    a = sin((y - v) / 2) ** 2 + cos(y) * cos(v) * sin((x - u) / 2) ** 2
    return 12_742_008.8 * asin(sqrt(min(a, 1)))


def distance_to_inner_port(point):
    x, y = point
    west, south, east, north = INNER_PORT
    return distance_m(point, (min(max(x, west), east), min(max(y, south), north)))


def summarize_point(point):
    if point is None:
        return None
    offset, position, speed = point
    return {
        "offset_s": offset,
        "distance_to_inner_rectangle_m": round(distance_to_inner_port(position), 1),
        "reported_sog_knots": speed,
    }


def track(row):
    family, name, mmsi = row
    params = {"from": FROM, "to": TO, "interval": 0, "limit": 180}
    doc, receipt = get_json(f"{TRACK_BASE}/{mmsi}/track", params)
    result = {"family": family, "name": name, "request": receipt}
    if doc is None:
        return result
    properties = doc["properties"]
    geo = doc.get("geometry")
    positions = geo["coordinates"] if geo else []
    if geo and geo["type"] == "Point":
        positions = [positions]
    if geo and geo["type"] not in {"LineString", "Point"}:
        raise ValueError("unsupported geometry")
    times = properties.get("times") or []
    speeds = properties.get("sog") or [None] * len(positions)
    if not (len(positions) == len(times) == len(speeds)):
        raise ValueError("unaligned coordinates, times and speeds")
    if len(times) != len(set(times)):
        raise ValueError("duplicate AIS times")
    if times != sorted(times):
        raise ValueError("AIS times out of order")
    points = [
        ((timestamp(time) - timestamp(TARGET)).total_seconds(), position, speed)
        for time, position, speed in zip(times, positions, speeds)
    ]
    inside = [time for time, position in zip(times, positions)
              if distance_to_inner_port(position) == 0]
    before = next((point for point in reversed(points) if point[0] <= 0), None)
    after = next((point for point in points if point[0] >= 0), None)
    result.update(
        track_points=len(points),
        inner_rectangle_points=len(inside),
        first_inner_utc=inside[0] if inside else None,
        last_inner_utc=inside[-1] if inside else None,
        nearest_before=summarize_point(before),
        nearest_after=summarize_point(after),
        network_credit=doc.get("attribution") or {},
        provider_interval_seconds=properties.get("interval"),
        truncated=properties.get("truncated"),
    )
    return result


def gothenburg(direction):
    params = {
        "count": 110,
        "from": "2026-07-13T22:00:00.000Z",
        "to": "2026-07-16T22:00:00.000Z",
        "sortOrder": "ASC",
    }
    headers = {
        "Accept": "application/json",
        "Referer": "https://www.portofgothenburg.com/maritime/arrivals-departures/",
        "User-Agent": "Mozilla/5.0",
    }
    doc, receipt = get_json(f"{PORT_BASE}/{direction}", params, headers)
    if doc is None:
        return {"request": receipt}
    candidates = [v for v in doc.values() if isinstance(v, list)]
    if len(candidates) != 1:
        raise ValueError("unexpected Gothenburg API response schema")
    values = candidates[0]
    matches = []
    for row in values:
        text = json.dumps(row, ensure_ascii=False).upper()
        if not any(name.upper() in text for name in ("Stena Germanica", "Stena Scandinavica")):
            continue
        public_fields = (
            "portcallId", "arrivalTime", "departureTime", "isActual", "name",
            "portCode", "quay", "quayName", "prevPort", "nextPort",
        )
        matches.append({key: row[key] for key in public_fields if key in row})
    return {"request": receipt, "total_rows": len(values), "matched": matches}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    families = (("long_route_ferry", LONG_FERRIES), ("local_ferry", LOCAL), ("other_civil", OTHER))
    track_inputs = [(family, name, mmsi) for family, group in families for name, mmsi in group.items()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        got = {name: pool.submit(gothenburg, name) for name in ("arrival", "departure")}
        rows = list(pool.map(track, track_inputs))
    receipt = {
        "target_utc": TARGET,
        "ais_period_utc": [FROM, TO],
        "ais_track_count": len(rows),
        "track_http_200": sum(row["request"]["http_status"] == 200 for row in rows),
        "ais": rows,
        "port_calls": {name: future.result() for name, future in got.items()},
    }
    args.output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
