"""Bounded clock and position reads for the three R2R route-envelope candidates."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import requests
from shapely.geometry import Point

from audit_routes import parse, registry, utc


BASE = "https://tds.coaps.fsu.edu/thredds/dodsC/samos/data/"
CANDIDATES = {
    "1360": "intermediate/NEPP/2022/NEPP_20220912v20001.nc",
    "5B0E": "intermediate/NEPP/2022/NEPP_20220915v20001.nc",
    "C426": "research/ZGOJ7/2025/ZGOJ7_20250331v30001.nc",
}


def read(path):
    with requests.get(BASE + path, auth=lambda request: request, stream=True, timeout=(7, 18),
                      headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        raw = response.raw.read(180_001, decode_content=True)
    if len(raw) > 180_000:
        raise ValueError("Selected observation columns exceeded the byte limit")
    return raw.decode(), {"path": path, "bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def check(candidate, products):
    ending, path = candidate
    (name, polygon), = ((name, polygon) for name, polygon in products.items()
                        if name.removesuffix(".SAFE").endswith("_" + ending))
    _, start, stop = parse(name)
    start, stop = utc(start), utc(stop)
    metadata, metadata_receipt = read(path + ".das")
    time_variable = re.search(r"\btime\s*\{([^}]+)", metadata)[1]
    units = re.search(r'String units "([^"]+)"', time_variable)[1]
    first = re.match(r"^(seconds|minutes) since (?:1-1-1980|1980-0?1-0?1)\b", units)
    if first is None:
        raise ValueError(f"Unexpected SAMOS units {units}")
    factor = 60 if first[1] == "minutes" else 1
    observations, position_receipt = read(path + ".ascii?time,lat,lon")
    observations = observations.split("---------------------------------------------", 1)[1]
    columns = []
    for column in ("time", "lat", "lon"):
        match = re.search(rf"^{column}\[(\d+)\]\s*\n([^\n]+)", observations, re.M)
        array = np.fromstring(match[2], sep=",")
        if len(array) != int(match[1]):
            raise ValueError(f"Incomplete SAMOS column {column}")
        columns.append(array)
    if len({len(values) for values in columns}) != 1:
        raise ValueError("SAMOS coordinate columns should share the same length")
    timer, latitude, longitude = columns
    valid = np.isfinite(timer) & np.isfinite(latitude) & np.isfinite(longitude)
    valid &= (np.abs(latitude) <= 90) & (longitude >= -180) & (longitude <= 360)
    timer = timer[valid] * factor
    epoch = datetime(1980, 1, 1, tzinfo=timezone.utc)
    start_seconds = (start - epoch).total_seconds()
    stop_seconds = (stop - epoch).total_seconds()
    midpoint = (start_seconds + stop_seconds) / 2
    midnight = (start.replace(hour=0, minute=0, second=0) - epoch).total_seconds()
    if not len(timer) or np.any(timer < midnight) or np.any(timer >= midnight + 86400):
        raise ValueError("SAMOS data did not reconstruct to the selected UTC date")
    points = [Point((lon + 180) % 360 - 180, lat)
              for lon, lat in zip(longitude[valid], latitude[valid])]
    in_polygon = np.fromiter((polygon.covers(point) for point in points), dtype=bool, count=len(points))
    near = (timer >= start_seconds - 180) & (timer <= stop_seconds + 180)
    nearest = float(timer[np.argmin(np.abs(timer - midpoint))])
    return {
        "public_product": name, "valid_daily_positions": int(valid.sum()),
        "positions_in_parent_all_day": int(in_polygon.sum()),
        "expanded_time_positions": int(near.sum()),
        "expanded_time_positions_in_parent": int((near & in_polygon).sum()),
        "nearest_sample_utc": (epoch + timedelta(seconds=nearest)).isoformat(),
        "nearest_sample_signed_offset_from_center_s": nearest - midpoint,
        "time_units": units, "receipts": [metadata_receipt, position_receipt],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    products = registry(args.catalogue_cache)
    with ThreadPoolExecutor(max_workers=3) as executor:
        outcome = list(executor.map(lambda candidate: check(candidate, products), CANDIDATES.items()))
    args.output.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
