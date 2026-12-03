"""Screen bounded official non-SAR optical catalogues against open Sentinel-1 IW Level-0 geometry."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import cos, radians
from pathlib import Path
import re

import requests
import shapely
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union


DLR = "https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/DESIS_HSI_L2A/items"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
FINLAND = "https://raw.githubusercontent.com/sykefi/marine-vessel-detection/main/dataset/{}_products.txt"
FIN_PASS = "20210922"
MIN_WATER_KM2 = 800.
WINDOW = timedelta(seconds=180)
LIMIT = 54_000
ACQUISITION_CLOCK = re.compile(r"\d{8}T\d{6}")
VIIRS = ("VNP03DNB", "VJ103DNB", "VJ203DNB")
AIRBORNE = ("AVIRIS-NG_L1B_radiance_2095", "AV3_L1B_RDN_2356")
VIIRS_PASSES = {"A9F8", "E642", "DD75", "60F5", "8693", "3AED", "D3C7", "44A7", "5996", "C426"}


def parse_time(stamp):
    return datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def request(url, params=None, cap=LIMIT):
    with requests.get(url, params=params, timeout=(6, 11), stream=True,
                      auth=lambda req: req, headers={"Accept-Encoding": "identity"}) as r:
        r.raise_for_status()
        raw = r.raw.read(cap + 1, decode_content=True)
    if len(raw) > cap:
        raise ValueError("Metadata exceeded the predeclared byte cap")
    return raw, dict(bytes=len(raw), sha256=sha256(raw).hexdigest(), status=200)


def catalogue(cache):
    parents = {name: shapely.make_valid(Polygon(max(item["points"], key=len)))
               for file in sorted(cache.glob("cmr[0-9]*.json"))
               for name, item in json.loads(file.read_bytes()).items()}
    day = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
    row, = [item for item in day if item["Name"].endswith("_C426.SAFE")]
    parents[row["Name"].removesuffix(".SAFE")] = shapely.make_valid(shape(row["GeoFootprint"]))
    if len(parents) != 145:
        raise ValueError("Expected all 145 independently catalogue-matched Level-0 parents")
    ocean, = json.loads((cache / "ocean.json").read_bytes())["features"]
    mask = shapely.make_valid(shape(ocean["geometry"])).simplify(.025, preserve_topology=True)
    chosen = {}
    for name, footprint in parents.items():
        if not -56. <= footprint.centroid.y <= 56.:
            continue
        scale = 12364. * cos(radians(footprint.centroid.y))
        water = footprint.intersection(mask)
        approx = water.area * scale
        if approx < MIN_WATER_KM2:
            continue
        first, last = [parse_time(item) for item in ACQUISITION_CLOCK.findall(name)[:2]]
        if first >= last:
            raise ValueError("Unexpected published Level-0 acquisition clock")
        chosen[name] = (footprint, water, first, last, round(approx, 3))
    return parents, chosen


def cmr_polygons(entry):
    polys = []
    for geometry in entry.get("polygons", []):
        for ring in geometry:
            numbers = [float(term) for term in ring.split()]
            coordinate_pairs = list(zip(numbers[1::2], numbers[::2]))
            polys.append(shapely.make_valid(Polygon(coordinate_pairs)))
    if not polys:
        for rect in entry.get("boxes", []):
            south, west, north, east = map(float, rect.split())
            polys.append(box(west, south, east, north))
    return unary_union(polys)


def inspect(dataset, area=None, first=None, last=None, water=None):
    bounds = {"bbox" if dataset == "DESIS" else "bounding_box": ",".join(map(str, area.bounds))} if area is not None else {}
    if first is not None:
        endpoints = [item.isoformat().replace("+00:00", "Z") for item in (first - WINDOW, last + WINDOW)]
        bounds["datetime" if dataset == "DESIS" else "temporal"] = ("/" if dataset == "DESIS" else ",").join(endpoints)
    limit = 12 if area is not None else 1
    if dataset == "DESIS":
        response, metadata = request(DLR, dict(bounds, limit=limit))
        doc = json.loads(response)
        if doc["type"] != "FeatureCollection":
            raise ValueError("Unexpected DESIS catalogue response")
        raw = doc["features"]
        info = [(item["id"], item["properties"].get("datetime", item["properties"].get("start_datetime")),
                 shapely.make_valid(shape(item["geometry"]))) for item in raw]
    else:
        response, metadata = request(CMR, dict(bounds, page_size=limit, short_name=dataset))
        raw = json.loads(response)["feed"]["entry"]
        info = [(item.get("producer_granule_id", item["id"]), item.get("time_start"), cmr_polygons(item)) for item in raw]
    if area is not None and len(info) >= limit:
        raise ValueError("Result page requires bounded pagination")
    keep = []
    for identifier, utc, geometry in info:
        if area is None or (not geometry.is_empty and area.intersects(geometry)):
            near_water = None if water is None else not (geometry.is_empty or water.intersection(geometry).area == 0)
            keep.append(dict(id=identifier, utc=utc, geometry_available=not geometry.is_empty,
                             overlaps_nominal_water=near_water))
    return {**metadata, "returned_features": len(info), "missing_geometry_features": sum(g.is_empty for _, _, g in info),
            "positive_intersections": keep}


def run(cache):
    parents, chosen = catalogue(cache)
    base = ("DESIS", "EMITL1BRAD")
    jobs = [((name, key), values) for name, values in chosen.items() for key in base]
    for name, values in chosen.items():
        foot, _, first, _, _ = values
        if name.rsplit("_", 1)[1] in VIIRS_PASSES:
            jobs.extend(((name, key), values) for key in VIIRS if key != "VJ203DNB" or first.year >= 2023)
        if -175 < foot.centroid.x < -50:
            jobs.extend(((name, key), values) for key in AIRBORNE if key != "AV3_L1B_RDN_2356" or first.year >= 2023)

    def real(job):
        (name, dataset), (footprint, water, first, last, area) = job
        try:
            # Use the whole RAW envelope as a conservative temporal and spatial intake.
            out = inspect(dataset, footprint, first, last, water)
            return name, dataset, out
        except (requests.RequestException, ValueError, KeyError) as exc:
            return name, dataset, {"error": type(exc).__name__}

    with ThreadPoolExecutor(7) as pool:
        positives = {key: pool.submit(inspect, key) for key in (*base, *VIIRS, *AIRBORNE)}
        lists = {key: pool.submit(request, FINLAND.format(key), None, 4_096) for key in ("train", "test")}
        evidence = list(pool.map(real, jobs))
        controls = {key: item.result() for key, item in positives.items()}
        source_lists = {key: item.result() for key, item in lists.items()}
    if not all(record["returned_features"]==1 for record in controls.values()):
        raise ValueError("Catalogue positive control failed")
    grouped = {name: {"approximate_water_area_km2": chosen[name][-1], "sources": {}} for name in sorted(chosen)}
    for name, key, stats in evidence:
        grouped[name]["sources"][key] = stats
    labels = {}
    radar_dates = {ACQUISITION_CLOCK.findall(name)[0][:8] for name in parents}
    date_only_hits = set()
    for split, (data, audit) in source_lists.items():
        products = data.decode("utf-8").splitlines()
        clocks = [ACQUISITION_CLOCK.findall(row)[0] for row in products]
        date_only_hits.update(row for row, clock in zip(products, clocks) if clock[:8] in radar_dates)
        labels[split] = {**audit, "official_list": FINLAND.format(split), "image_rows": len(products),
                         "sensing_clocks": sorted(set(clocks)), "matches_finnish_level_0_date": sum(t.startswith(FIN_PASS) for t in clocks),
                         "matches_any_level_0_catalogue_date": sum(t[:8] in radar_dates for t in clocks)}
    totals = {}
    keys = sorted({key for _,key,_ in evidence})
    for key in keys:
        rows = [summary for _,source,summary in evidence if source == key]
        totals[key] = dict(host_calls=len(rows), accepted=sum("status" in row for row in rows),
                           failed=sum("error" in row for row in rows), bytes=sum(row.get("bytes", 0) for row in rows),
                           bbox_hits=sum(row.get("returned_features", 0) for row in rows),
                           exact_returns=sum(len(row.get("positive_intersections", [])) for row in rows),
                           nominal_sea_intersections=sum(bool(item["overlaps_nominal_water"]) for row in rows
                                                         for item in row.get("positive_intersections", [])))
    if len(date_only_hits) > 5:
        raise ValueError("The label catalogue date comparison exceeds its metadata-query cap")
    comparisons = []
    for label in sorted(date_only_hits):
        raw, meta = request(CDSE, {"$filter": f"Name eq '{label}'", "$top": 2,
                                   "$select": "Name,ContentDate,GeoFootprint"}, 8_000)
        official, = json.loads(raw)["value"]
        capture = datetime.fromisoformat(official["ContentDate"]["Start"].replace("Z", "+00:00"))
        geom = shape(official["GeoFootprint"])
        for name, parent in parents.items():
            first, last = [parse_time(item) for item in ACQUISITION_CLOCK.findall(name)[:2]]
            if first.date() == capture.date():
                delay = max(0., (capture - last).total_seconds(), (first - capture).total_seconds())
                comparisons.append(dict(optical_product=label, optical_utc=capture.isoformat(), raw_product=name,
                                        exact_nominal_polygons_intersect=geom.intersects(parent),
                                        seconds_from_raw_interval=delay, official_query=CDSE, **meta))
    return dict(radar_parents_checked=len(parents), planned_parent_count=len(chosen), approximate_ocean_gate_km2=MIN_WATER_KM2,
                parent_latitude_gate_degrees=[-56,56], ocean_mask_simplification_degrees=.025,
                timing_window_extension_seconds=int(WINDOW.total_seconds()), timing_clock="published raw instrument product name",
                census_or_detector_scored=False, optical_or_radar_pixels_read=False, contains_individual_data=False,
                official_uris=dict(DESIS=DLR, NASA_CMR=CMR), source_positive_controls=controls, source_totals=totals,
                syke_annotated_optical_scene_lists=labels, syke_date_only_products=comparisons, case_checks=grouped)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.catalog_cache)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"parents": report["planned_parent_count"], "totals": report["source_totals"],
                      "label_lists":report["syke_annotated_optical_scene_lists"]}, sort_keys=True), flush=True)
