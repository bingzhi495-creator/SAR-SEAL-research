"""Measure local geometry/time overlap with open optical metadata, no image download."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform, unary_union

DAYS = ("20200824", "20200910")
EARTH = "https://earth-search.aws.element84.com/v1/search"
PC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
ARCHIVES = {
    "sentinel2": (EARTH, "sentinel-2-l2a"),
    "landsat": (PC, "landsat-c2-l2"),
}


def date_value(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def stac_search(url, collection, box, day):
    center = day.replace(hour=0, minute=0, second=0, microsecond=0)
    begin = (center - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = (center + timedelta(days=2) - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = urlencode({"collections": collection, "bbox": ",".join(map(str, box)),
                         "datetime": begin + "/" + end, "limit": 100})
    headers = {"User-Agent": "Open-coastal-observation-study/1.0"}
    items, visited = {}, set()
    request_url = url + "?" + payload
    for _ in range(8):
        address = urlsplit(request_url)
        if address.scheme != "https" or address.netloc != urlsplit(url).netloc or request_url in visited:
            raise ValueError("invalid or repeated metadata pagination URL")
        visited.add(request_url)
        with urlopen(Request(request_url, headers=headers), timeout=22) as response:
            body = response.read(9_000_001)
        if len(body) > 9_000_000:
            raise ValueError("unexpected metadata volume")
        page = json.loads(body)
        for item in page["features"]:
            items[item["id"]] = item
        following = [link for link in page.get("links", []) if link.get("rel") == "next"]
        if not following:
            return list(items.values())
        link, = following
        if link.get("method", "GET") != "GET":
            raise ValueError("unexpected pagination protocol")
        request_url = urljoin(request_url, link["href"])
    raise ValueError("unexpected page count on bounded optical query")


def summarize(items, day, water, project_xy):
    coverage = defaultdict(list)
    granules, footprints = defaultdict(int), {}
    seconds = {}
    day_cloud = []
    area = water.area
    for item in items:
        properties = item["properties"]
        moment = date_value(properties["datetime"])
        overlap = water.intersection(transform(project_xy, shape(item["geometry"])))
        if not overlap.area > 0:
            continue
        delta = (moment - day).total_seconds()
        key = "same_utc_day" if moment.date() == day.date() else "adjacent_utc_days"
        keys = ("plus_minus_30_minutes", key) if abs(delta) <= 1800 else (key,)
        for label in keys:
            coverage[label].append(overlap)
            granules[label] += 1
            if label not in seconds or abs(delta) < abs(seconds[label]):
                seconds[label] = delta
        if key == "same_utc_day" and properties.get("eo:cloud_cover") is not None:
            day_cloud.append(float(properties["eo:cloud_cover"]))
        footprints[item["id"]] = overlap.area
    groups = ("plus_minus_30_minutes", "same_utc_day", "adjacent_utc_days")
    return {
        "catalogue_items_in_coarse_bbox": len(items),
        "intersecting_total_footprints": len(footprints),
        "days": {label: {
            "intersecting_items": granules[label],
            "water_polygon_area_fraction": round(unary_union(coverage[label]).area / area, 6),
            "closest_offset_minutes": round(seconds[label] / 60., 3) if label in seconds else None,
        } for label in groups},
        "same_utc_day_item_cloud_cover_range_percent": [min(day_cloud), max(day_cloud)] if day_cloud else None,
    }


def audit(project):
    transformer = Transformer.from_crs(4326, 32631, always_xy=True).transform
    input_days, tasks = {}, {}
    for day in DAYS:
        folder = project / "later_acquisitions" / day / "private"
        product = json.loads((folder / "selection.json").read_bytes())["product"]
        tokens = re.findall(r"[0-9]{8}T[0-9]{6}", product)
        terms = [datetime.strptime(t, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for t in tokens]
        assert len(terms) == 2 and terms[0].strftime("%Y%m%d") == day
        moment = terms[0] + (terms[1] - terms[0]) / 2.
        record = json.loads((folder / "water_ne.geojson").read_bytes())
        geographic = shape(record["features"][0]["geometry"])
        west, south, east, north = geographic.bounds
        # Coarsen search bounds to integer degrees. All exact intersections stay local.
        box = (math.floor(west), math.floor(south), math.ceil(east), math.ceil(north))
        input_days[day] = moment, transform(transformer, geographic)
        for label, source in ARCHIVES.items():
            tasks[(day, label)] = (*source, box, moment)

    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        pending = {key: executor.submit(stac_search, *args) for key, args in tasks.items()}
        result = {}
        for day, (time, water) in input_days.items():
            by_archive = {}
            for label in ARCHIVES:
                items = pending[(day, label)].result()
                by_archive[label] = summarize(items, time, water, transformer)
            result[day] = {"sar_midpass_utc": time.isoformat(),
                           "water_polygon_area_km2": round(water.area / 1.e6, 4), "optical": by_archive}
    return {"catalogue_endpoints": {k: list(v) for k, v in ARCHIVES.items()},
            "optical_search_utc_days_each_side": 1,
            "water_polygon_source": "public development chart Natural Earth search geometry",
            "coverage_semantics": "metadata footprint union before cloud and pixel validity filters",
            "results": result, "image_pixels_read": False, "formal_confirmation_scored": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    result = audit(args.project)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
