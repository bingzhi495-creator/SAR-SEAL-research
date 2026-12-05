"""Screen missing R2R cruise boundaries on preregistered coastal Sentinel-1 dates."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from urllib.parse import quote

import requests
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research_ship_track_admission"))
from audit_routes import parse, registry, utc

R2R = "https://service.rvdata.us/api/"
SCENES = frozenset("82C1 8693 D3C7 6669 C1E0 44A7 2AE9 5996 1F23 4BEE 1A67 01DD 3244 DD75 3AED 8E65".split())
LIMIT = 750_000
UTC_KEYS = ("depart_date", "arrive_date")
BBOX_KEYS = ("longitude_min", "latitude_min", "longitude_max", "latitude_max")


def read(path, allow_null=False):
    with requests.get(R2R + path, auth=lambda request: request, timeout=(7, 20),
                      stream=True, headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        body = response.raw.read(LIMIT + 1, decode_content=True)
    payload = json.loads(body) if len(body) <= LIMIT else None
    if (allow_null and payload and payload.get("data") is None
            and payload.get("status") in ("200", 200, "204", 204, "422", 422)):
        return None, {"path": path, "bytes": len(body), "sha256": sha256(body).hexdigest(),
                      "provider_status": payload["status"]}
    if not payload or payload.get("status") not in ("200", 200) or not isinstance(payload.get("data"), list):
        raise ValueError(f"Unexpected bounded catalogue response to {path}")
    return payload["data"], {"path": path, "bytes": len(body), "sha256": sha256(body).hexdigest()}


def valid_bbox(row):
    try:
        west, south, east, north = (float(row[key]) for key in BBOX_KEYS)
    except (TypeError, ValueError, KeyError):
        return False
    return all(map(math.isfinite, (west, south, east, north))) and (
        -180 <= west < east <= 180 and -90 <= south < north <= 90
    )


def screen_day(item):
    day, (product, _) = item
    rows, receipt = read("cruise/?date=" + day.isoformat())
    missing = []
    for row in rows:
        start, stop = (date.fromisoformat(row[key]) for key in UTC_KEYS)
        if not start <= day <= stop:
            raise ValueError(f"Departure date interval for {row['cruise_id']} disagrees with query")
        if not valid_bbox(row):
            missing.append({"cruise": row["cruise_id"], "vessel": row["vessel_name"],
                            "ices_code": row["vessel_ices_code"], "date": day.isoformat(),
                            "provider_dates": [start.isoformat(), stop.isoformat()], "product": product})
    return receipt, len(rows), missing


def track(cruise, names, registry_):
    entries, receipt = read("nav_tracks/?cruise_id=" + quote(cruise, safe=""), allow_null=True)
    if entries is None:
        return {"receipt": receipt, "official_track_read": "provider_returned_no_geometry"}
    if any(row["cruise_id"].casefold() != cruise.casefold() for row in entries):
        raise ValueError(f"Navigation query returned other cruise IDs for {cruise}")
    shapes = [shape(row["gis_geom"]) for row in entries if row.get("gis_geom")]
    if any(x.geom_type not in ("LineString", "MultiLineString") or not x.is_valid for x in shapes):
        raise ValueError(f"Unexpected navigation geometry for {cruise}")
    pieces = [piece for geom in shapes for piece in (geom.geoms if geom.geom_type == "MultiLineString" else (geom,))]
    crossing = sum(any(abs(a[0] - b[0]) > 180 for a, b in zip(line.coords, list(line.coords)[1:])) for line in pieces)
    return {"receipt": receipt, "segment_count": len(pieces),
            "vertices": sum(len(line.coords) for line in pieces), "date_line_segments": crossing,
            "parents_intersecting_simplified_track": sorted(name for name in names if not crossing and
                                                             any(x.intersects(registry_[name]) for x in shapes))}


def audit(cache):
    products = registry(cache)
    selected = {utc(parse(name)[1]).date(): (name, geom) for name, geom in products.items()
                if name.removesuffix(".SAFE").split("_")[-1] in SCENES}
    if len(selected) != len(SCENES):
        raise ValueError("Incorrect deterministic coastal selection")
    with ThreadPoolExecutor(max_workers=5) as executor:
        batches = list(executor.map(screen_day, sorted(selected.items())))
        missing = [row for _, _, rows in batches for row in rows]
        by_cruise = defaultdict(set)
        for entry in missing:
            by_cruise[entry["cruise"]].add(entry["product"])
        cruises = sorted(by_cruise)
        def fetch(cruise):
            try:
                return track(cruise, by_cruise[cruise], products)
            except (requests.RequestException, ValueError):
                return {"official_track_read": "request_failed"}
        tracks = dict(zip(cruises, executor.map(fetch, cruises)))
    return {"parent_scenes": len(selected), "day_queries": [receipt for receipt, _, _ in batches],
            "provider_cruise_day_rows": sum(n for _, n, _ in batches), "missing_bound_pairs": missing,
            "distinct_missing_cruises": len(by_cruise), "navigation": tracks}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.catalogue_cache)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
