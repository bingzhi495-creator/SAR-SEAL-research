"""Screen two actual-read RAW parents against public astronaut-photo and civil event clocks."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from zoneinfo import ZoneInfo

import requests
from shapely.geometry import Polygon


HERE = Path(__file__).resolve().parent
METHOD_DIR = HERE.parent / "iss_optical_overlap_probe"
sys.path.insert(0, str(METHOD_DIR))
METHOD = runpy.run_path(str(METHOD_DIR / "probe.py"))
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
PARENTS = {"ADC5": "G2357454051-ASF", "5996": "G3621632688-ASF"}
EVENTS = {
    "youth_match_racing": ("https://events.pya.org.pl/res/regatta/d2c09771-f154-419a-9165-8ccf85dfc84c.pdf", 10),
    "open_skiff": ("https://events.pya.org.pl/res/regatta/aa191d8d-1222-4336-b64d-e92ef1493c10.pdf", 11),
}


def public(url, limit, params=None):
    with requests.get(url, stream=True, auth=lambda request: request, params=params,
                      headers={"Accept-Encoding": "identity"}, timeout=(5, 15)) as response:
        response.raise_for_status()
        body = response.raw.read(limit + 1, decode_content=True)
        if len(body) > limit:
            raise ValueError("The response exceeded its research metadata bound")
        return response.url, body


def as_utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def parent(name, identifier):
    url, body = public(CMR, 20_000, {"concept_id": identifier})
    entry, = json.loads(body)["feed"]["entry"]
    if entry["id"] != identifier or not entry["producer_granule_id"].endswith(name):
        raise ValueError("Unexpected original RAW product")
    ring, = entry["polygons"]
    values = iter(map(float, ring[0].split()))
    area = Polygon((lon, lat) for lat, lon in zip(values, values))
    if not area.is_valid or area.is_empty:
        raise ValueError("Invalid official CMR mother footprint")
    start, end = (as_utc(entry[key]) for key in ("time_start", "time_end"))
    tiles = list(METHOD["intersecting_tiles"](area, 7))
    return (name, start, end, area, tiles), {"source": url, "bytes": len(body), "sha256": sha256(body).hexdigest()}


def audit():
    with ThreadPoolExecutor(6) as pool:
        sources = dict(zip(PARENTS, pool.map(lambda row: parent(*row), PARENTS.items()), strict=True))
        addresses = sorted({key for region, _ in sources.values() for key in region[4]})
        if len(addresses) != 8:
            raise ValueError("Unexpected bounded JSC footprint tile count")
        tiles = dict(zip(addresses, pool.map(lambda key: METHOD["tile"](*key, limit=120_000), addresses), strict=True))
        if any(meta["status"] != 200 or meta["truncated"] for meta, _ in tiles.values()):
            raise ValueError("At least one public footprint tile lacked a complete anonymous response")
    optical = {key: METHOD["compare"](region, tiles) for key, (region, _) in sources.items()}
    naval = {}
    poland_end = sources["5996"][0][2]
    for name, (url, hour) in EVENTS.items():
        local = datetime(2025, 7, 24, hour, tzinfo=ZoneInfo("Europe/Warsaw"))
        instant = local.astimezone(timezone.utc)
        naval[name] = {"source": url, "planned_local": local.isoformat(), "planned_utc": instant.isoformat(),
                       "seconds_after_raw_end": (instant - poland_end).total_seconds(), "actual_positions": 0}
    return {"CMR_raw_metadata": {name: proof for name, (_, proof) in sources.items()},
            "JSC_tile_source": METHOD["tile"].__globals__["TILE_URI"],
            "JSC_tile_metadata": {"/".join(map(str, key)): dict(meta, raw_features=sum(len(features) for _, _, features in layers))
                                  for key, (meta, layers) in tiles.items()},
            "JSC_published_georeferenced_subset": optical, "civil_sporting_schedules_manually_checked": naval,
            "photo_pixels_read": 0, "new_radar_samples_read": 0, "formal_scored_water_km2": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.write_text(result, encoding="utf-8", newline="\n")
