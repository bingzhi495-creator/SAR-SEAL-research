"""Join public optical archive metadata to the existing 145 RFInject IW mother footprints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import runpy
from urllib.parse import urljoin, urlparse

import requests
from shapely import make_valid, wkt
from shapely.geometry import box, shape


HERE = Path(__file__).resolve().parent
REGISTRY = HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"
PLANET = "https://www.planet.com/data/stac/catalog.json"
PLANET_NEW = "https://data.source.coop/planet/disasterdata/catalog.json"
EMS = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/"
EMS_INDEX = "https://mapping.emergency.copernicus.eu/activations/api/activations/"
WINDOW = 180
NEIGHBOURHOOD_DEGREES = 4
ACTIVATION_DAYS = 14
REQUEST_LIMIT = 350
RESPONSE_LIMIT = 700_000


def timed(value):
    if not value:
        return None
    value = re.sub(r"\.(\d+)(?=Z|[+-]\d\d:\d\d|$)", lambda match: "." + match[1][:6].ljust(6, "0"), value)
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def iso(value):
    return value.isoformat().replace("+00:00", "Z")


def delta(start, stop, image_start, image_end):
    return max(0, (image_start - stop).total_seconds(), (start - image_end).total_seconds())


def read_json(url, params=None):
    try:
        with requests.get(url, params=params, timeout=(8, 20), stream=True, auth=lambda request: request,
                          headers={"Accept-Encoding": "identity"}) as response:
            raw = response.raw.read(RESPONSE_LIMIT + 1, decode_content=True)
            info = {"url": response.url, "http": response.status_code, "bytes": len(raw)}
            if len(raw) > RESPONSE_LIMIT:
                return None, info | {"state": "bounded_prefix_only"}
            if response.status_code != 200:
                return None, info | {"state": "public_http_error"}
    except requests.RequestException as exc:
        return None, {"url": url, "http": None, "bytes": 0, "state": type(exc).__name__}
    return json.loads(raw), info


def archive_bounds(collection, parents):
    bounds = [box(*values) for values in collection["extent"]["spatial"]["bbox"]]
    intervals = [(timed(a), timed(b)) for a, b in collection["extent"]["temporal"]["interval"]]
    return [name for name, (geometry, start, stop) in parents.items()
            if any(b.intersects(geometry) for b in bounds)
            and any((lo is None or lo <= stop + timedelta(seconds=WINDOW))
                    and (hi is None or hi >= start - timedelta(seconds=WINDOW)) for lo, hi in intervals)]


def public_links(url, node, keep_items=True):
    relations = {"child", "item"} if keep_items else {"child"}
    links = [urljoin(url, link["href"]) for link in node["links"] if link["rel"] in relations]
    return [link for link in links if urlparse(link).hostname in {"www.planet.com", "data.source.coop"}]


def planet(parents):
    root, root_info = read_json(PLANET)
    selected = ("open-skysat-data/", "disasters/", "education/")
    found = public_links(PLANET, root)
    queue = sorted({PLANET_NEW} | {u for u in found if any(f"/stac/{key}" in u for key in selected)})
    seen = {PLANET}
    rows = []
    matches = []
    exact_clock = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        while queue:
            if len(seen) + len(queue) > REQUEST_LIMIT:
                raise ValueError("Planet metadata remains beyond the bounded request count")
            wave, queue = queue, []
            seen.update(wave)
            for url, (node, info) in zip(wave, pool.map(read_json, wave)):
                row = dict(info)
                rows.append(row)
                if not node:
                    continue
                row.update(id=node["id"], type=node["type"])
                if node["type"] == "Feature":
                    properties = node["properties"]
                    start = timed(properties.get("start_datetime") or properties.get("datetime"))
                    stop = timed(properties.get("end_datetime") or properties.get("datetime"))
                    row["capture_utc"] = [iso(start), iso(stop)] if start and stop else None
                    row["has_geometry"] = bool(node.get("geometry"))
                    if start and stop and node.get("geometry"):
                        geo = make_valid(shape(node["geometry"]))
                        for name, (foot, a, b) in parents.items():
                            if delta(a, b, start, stop) > WINDOW:
                                continue
                            exact_clock.append({"parent": name, "item": node["id"], "seconds": delta(a, b, start, stop)})
                            if geo.intersection(foot).area > 0:
                                matches.append(exact_clock[-1] | {"metadata": url})
                    continue
                candidates = None
                if node["type"] == "Collection":
                    candidates = archive_bounds(node, parents)
                    row["candidate_mother_count"] = len(candidates)
                    row["catalogue_extent"] = node["extent"]
                all_links = public_links(url, node)
                row["child_or_item_count"] = len(all_links)
                links = public_links(url, node, keep_items=candidates is None or bool(candidates))
                if len(links) > REQUEST_LIMIT:
                    raise ValueError(f"Size of the selected public STAC branch exceeds cap: {url}")
                queue.extend(links)
            queue = sorted(set(queue) - seen)
    return {"root": root_info, "root_child_branches": found, "selected_old_branches": list(selected),
            "nodes": rows, "item_clock_checks": exact_clock, "matches": matches}


def pages(url, maximum):
    rows, receipts = [], []
    for offset in range(0, maximum, 100):
        payload, meta = read_json(url, {"limit": 100, "offset": offset})
        receipts.append(meta)
        if payload is None:
            raise RuntimeError(f"Catalogue page was unavailable: {url}")
        rows.extend(payload["results"])
        if not payload["next"]:
            if len(rows) != payload["count"] or len({row['code'] for row in rows}) != len(rows):
                raise ValueError("Catalogue coverage inconsistent with declared totals")
            return rows, receipts
    raise ValueError(f"Catalogue pagination exceeded fixed bound: {url}")


def activation_neighbours(activation, parents):
    issued = timed(activation.get("activationTime"))
    if not issued or not activation.get("centroid"):
        return []
    centrum = wkt.loads(activation["centroid"])
    return [name for name, (foot, a, b) in parents.items()
            if abs((a - issued).total_seconds()) <= ACTIVATION_DAYS * 86400
            and foot.distance(centrum) <= NEIGHBOURHOOD_DEGREES]


def detail(code, candidates, parents):
    document, info = read_json(EMS + "public-activations/", {"code": code})
    result = {"code": code, "neighbour_parents": sorted(candidates), "query": info}
    if not document or not document.get("results"):
        return result | {"state": "details_unavailable"}
    activation, = document["results"]
    products = set()
    images = {}
    missing = 0
    missing_extent_rows = 0
    scope = []
    for aoi in activation.get("aois", []):
        for product in aoi.get("products", []):
            products.add(product["id"])
            extent = product.get("extent") or aoi.get("extent")
            area = make_valid(wkt.loads(extent)) if extent else None
            for image in product.get("images", []):
                identity = image.get("uuid") or image.get("fileName")
                time = timed(image.get("acquisitionTime"))
                if not identity or not time:
                    missing += 1
                    continue
                key = (image.get("sensorName"), image.get("fileName") or identity, iso(time))
                images[key] = str(image.get("sensorType", "")).lower()
                missing_extent_rows += int(area is None)
                if area is None or images[key] != "optical":
                    continue
                for name in candidates:
                    geom, a, b = parents[name]
                    if geom.intersection(area).area > 0:
                        scope.append((name, key, delta(a, b, time, time)))
    summary = sorted(set(scope), key=lambda value: (value[2], value[0], value[1]))
    return result | {"state": "detail_read", "products": len(products), "unique_input_images": len(images),
                     "sensors": dict(Counter(key[0] or "unknown" for key in images)),
                     "first_input_clock": min((key[2] for key in images), default=None),
                     "last_input_clock": max((key[2] for key in images), default=None),
                     "clocks_unknown": missing, "extent_unknown_input_rows": missing_extent_rows,
                     "optical_aoi_parent_pairs": len(summary),
                     "nearest_optical_aoi_parent": summary[0] if summary else None,
                     "near_window_optical_aoi_parents": [row for row in summary if row[2] <= WINDOW]}


def ems(parents):
    master, receipts = pages(EMS_INDEX, 1300)
    recent, recent_receipts = pages(EMS + "public-activations-info/", 400)
    recent_codes = {row["code"] for row in recent}
    shortlist = [(row["code"], activation_neighbours(row, parents)) for row in master if row.get("drmPhase") == "response"]
    shortlist = [(code, candidates) for code, candidates in shortlist if candidates]
    if len(shortlist) > 90:
        raise ValueError("EMS details shortlist exceeds bounded request count")
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(detail, code, candidates, parents) for code, candidates in shortlist]
        control = pool.submit(detail, "EMSR842", [], parents)
    results = [item.result() for item in tasks]
    return {"master_activations": len(master), "master_response_activations": sum(row.get("drmPhase") == "response" for row in master),
            "recent_detail_catalogue_activations": len(recent), "master_page_receipts": receipts,
            "recent_page_receipts": recent_receipts, "centroid_buffer_degrees": NEIGHBOURHOOD_DEGREES,
            "activation_search_days_either_direction": ACTIVATION_DAYS,
            "shortlist_recent_count": sum(code in recent_codes for code, _ in shortlist),
            "detail_results": results, "positive_control": control.result()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Existing ordinary CMR footprint catalogue cache")
    parser.add_argument("--output", type=Path, default=HERE / "receipt.json")
    args = parser.parse_args()
    reader = runpy.run_path(str(REGISTRY))
    parents = {name: (foot, *[reader["utc"](t) for t in reader["parse"](name)[1:]])
               for name, foot in reader["registry"](args.cache).items()}
    years = Counter(str(start.year) for _, start, _ in parents.values())
    with ThreadPoolExecutor(max_workers=2) as pool:
        planet_job = pool.submit(planet, parents)
        ems_job = pool.submit(ems, parents)
    result = {"parent_count": len(parents), "parent_years": dict(sorted(years.items())),
              "first_parent_utc": iso(min(start for _, start, _ in parents.values())),
              "last_parent_utc": iso(max(stop for _, _, stop in parents.values())), "interval_pad_s": WINDOW,
              "planet": planet_job.result(), "ems": ems_job.result()}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
