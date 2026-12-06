"""Anonymous, bounded optical catalogue intersection with the 145 public IW parents."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import sleep

from pyproj import Transformer
import requests
import shapely
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
REGISTRY = HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
DLR = "https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/ENMAP_HSI_L2A/items"
CARBON = "https://api.carbonmapper.org/api/v1/stac"
INPE = "https://data.inpe.br/bdc/stac/v1/search"
CBERS = ("CB4-PAN5M-L4-DN-1", "CB4A-WPM-L2-DN-1", "CB4A-WPM-L4-DN-1", "CB4-PAN5M-L2-DN-1")
ASTER = "C3306888411-LPCLOUD"
ECOSTRESS = "C4187075396-LPCLOUD"
ECOSTRESS_002 = "C2076087338-LPCLOUD"
SPAN = timedelta(seconds=180)
PAGE = 50
CAP = 600_000
AREA = Transformer.from_crs(4326, 6933, always_xy=True).transform


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def iso(time):
    return time.isoformat().replace("+00:00", "Z")


def get(url, params=None):
    for attempt in range(3):
        try:
            with requests.get(url, params=params, headers={"Accept": "application/json",
                                                            "Accept-Encoding": "identity"},
                              auth=lambda req: req, timeout=(7, 17), stream=True) as response:
                response.raise_for_status()
                raw = response.raw.read(CAP + 1, decode_content=True)
                if len(raw) > CAP:
                    raise ValueError("Public metadata response exceeded the registered byte cap")
                return json.loads(raw), {
                    "bytes": len(raw), "sha256": sha256(raw).hexdigest(), "http": response.status_code,
                    "cmr_hits": int(hits) if (hits := response.headers.get("CMR-Hits")) is not None else None,
                }
        except (requests.RequestException, TimeoutError):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def native_geometry(entry):
    polygons = []
    for group in entry.get("polygons", []):
        for ring in group:
            coords = [float(x) for x in ring.split()]
            polygons.append(shapely.make_valid(Polygon(zip(coords[1::2], coords[::2]))))
    if polygons:
        return "catalogue_polygon", unary_union(polygons)
    for rectangle in entry.get("boxes", []):
        south, west, north, east = map(float, rectangle.split())
        polygons.extend([box(west, south, east, north)] if west <= east else
                        [box(west, south, 180., north), box(-180., south, east, north)])
    return ("catalogue_bbox" if polygons else "missing"), unary_union(polygons)


def cmr_record(entry):
    kind, geometry = native_geometry(entry)
    assets = entry.get("links", [])
    return (entry.get("producer_granule_id", entry["title"]), entry["id"], entry["collection_concept_id"],
            utc(entry["time_start"]), utc(entry.get("time_end") or entry["time_start"]), geometry, kind,
            {"has_vnir_link": any("vnir" in a.get("href", "").lower() for a in assets),
             "archive_link_hosts": sorted({a["href"].split("/")[2] for a in assets
                                           if a.get("href", "").startswith("https://")})})


def stac_record(entry):
    p = entry["properties"]
    first = p.get("start_datetime") or p["datetime"]
    last = p.get("end_datetime") or p["datetime"]
    geometry = shapely.make_valid(shape(entry["geometry"])) if entry.get("geometry") else Polygon()
    return (entry["id"], entry["id"], entry["collection"], utc(first), utc(last), geometry,
            "catalogue_polygon" if not geometry.is_empty else "missing",
            {"cloud_cover": p.get("eo:cloud_cover"), "nominal_gsd_m": p.get("gsd"),
             "platform": p.get("platform"), "assets": sorted(entry.get("assets", {}))})


def lookup(source, collections, rectangle=None, first=None, last=None, limit=PAGE):
    if source == "NASA":
        params = {"page_size": limit, "collection_concept_id[]": list(collections)}
        if rectangle is not None:
            params |= {"bounding_box": rectangle, "temporal": f"{iso(first)},{iso(last)}"}
        doc, receipt = get(CMR, params)
        entries = doc["feed"]["entry"]
        if rectangle is not None and receipt["cmr_hits"] != len(entries):
            raise ValueError("NASA response was truncated")
        selected = [cmr_record(x) for x in entries]
    else:
        params = {"limit": limit}
        if rectangle is not None:
            params |= {"bbox": rectangle, "datetime": f"{iso(first)}/{iso(last)}"}
        if source in {"Carbon Mapper", "INPE"}:
            params["collections"] = ",".join(collections)
            url = CARBON + "/search" if source == "Carbon Mapper" else INPE
        else:
            params["f"] = "json"
            url = DLR
        doc, receipt = get(url, params)
        if doc["type"] != "FeatureCollection":
            raise ValueError("Expected a STAC feature collection")
        entries = doc["features"]
        if rectangle is not None and source == "INPE" and doc["context"]["matched"] != len(entries):
            raise ValueError("INPE response was truncated")
        if rectangle is not None and any(x.get("rel") == "next" for x in doc.get("links", [])):
            raise ValueError("STAC response was truncated")
        selected = [stac_record(x) for x in entries]
    if any(x[2] not in collections for x in selected):
        raise ValueError("Catalogue returned an unrequested collection")
    return selected, receipt


def group_key(source, collections, case):
    name, geom, first, last, area = case
    return (source, collections, name, geom, first, last, area)


def summarize(row, parent, water, start, stop):
    item, concept, collection, begin, end, geo, quality, metadata = row
    if end < start - SPAN or begin > stop + SPAN or geo.is_empty:
        return None
    covered = parent.intersection(geo)
    if covered.area <= 0:
        return None
    wet = water.intersection(geo)
    return dict(id=item, public_concept_id=concept, collection=collection,
                first_utc=iso(begin), last_utc=iso(end),
                geometry_type=quality,
                nominal_parent_km2=round(transform(AREA, covered).area / 1e6, 4),
                nominal_water_intersection_km2=round(transform(AREA, wet).area / 1e6, 4),
                nominal_overlap_raw_time_without_pad=start <= end and begin <= stop,
                seconds_from_raw_interval=round(max(0., (start - end).total_seconds(),
                                                     (begin - stop).total_seconds()), 4),
                metadata=metadata)


def inspect(job):
    source, collections, name, parent, first, last, water = job
    try:
        envelope = ",".join(map(str, parent.bounds))
        records, receipt = lookup(source, collections, envelope, first - SPAN, last + SPAN)
        valid = [item for x in records if (item := summarize(x, parent, water, first, last)) is not None]
        return name, source, {"receipt": receipt, "returned": len(records),
                              "returned_by_collection": dict(Counter(x[2] for x in records)),
                              "unusable_geometry": sum(x[6] == "missing" for x in records),
                              "intersections": valid}
    except (requests.RequestException, ValueError, KeyError) as failure:
        return name, source, {"error": f"{type(failure).__name__}: {str(failure)[:160]}"}


def control(source, collections):
    rows, receipt = lookup(source, collections, limit=1)
    if len(rows) != 1 or rows[0][5].is_empty:
        raise ValueError("Positive source control did not return valid geometry")
    item, _, key, start, stop, geo, kind, metadata = rows[0]
    envelope = ",".join(map(str, geo.bounds))
    # Whole seconds avoid a DLR spatial/temporal filter failure on subsecond bounds.
    known, support = lookup(source, (key,), envelope, start.replace(microsecond=0) - timedelta(seconds=1),
                            stop.replace(microsecond=0) + timedelta(seconds=1))
    if item not in {row[0] for row in known}:
        raise ValueError("Known item failed joint time and geometry control")
    unknown, disjoint = lookup(source, (key,), envelope, utc("1990-01-01T00:00:00Z"),
                               utc("1990-01-01T00:05:00Z"))
    if unknown:
        raise ValueError("Impossible-date control matched unexpectedly")
    return dict(item=item, collection=key, geometry_type=kind, source_check=receipt,
                combined_control=support, returned_at_positive_time=len(known), no_mission_control=disjoint)


def run(cache):
    registry = runpy.run_path(str(REGISTRY))
    raw = registry["registry"](cache)
    ocean, = json.loads((cache / "ocean.json").read_bytes())["features"]
    mask = shapely.make_valid(shapely.make_valid(shape(ocean["geometry"])).simplify(
        .025, preserve_topology=True))

    plan = []
    for name, footprint in sorted(raw.items()):
        _, a, b = registry["parse"](name)
        plan.append((name, footprint, registry["utc"](a), registry["utc"](b), footprint.intersection(mask)))

    carbon, carbon_retrieval = get(CARBON + "/collections")
    if any(link.get("rel") == "next" for link in carbon.get("links", [])):
        raise ValueError("Carbon Mapper catalogue requires complete collection pagination")
    rgb = {x["id"]: x["extent"]["temporal"]["interval"] for x in carbon["collections"]
           if x["id"].startswith("l2b-rgb-")}
    if not rgb or any(len(v) != 1 or any(value is None for value in v[0]) for v in rgb.values()):
        raise ValueError("Unexpected RGB collection catalogue")
    meta, aviris_check = get(CMR, {"short_name": "AV5_L1B_RDN_2483", "page_size": 1})
    aviris, = meta["feed"]["entry"]
    aviris_collection = aviris["collection_concept_id"]
    nasa_groups = ASTER, ECOSTRESS, ECOSTRESS_002, aviris_collection
    enmap = ("ENMAP_HSI_L2A",)
    earliest = utc("2022-04-27T00:00:00Z")
    jobs = []
    for case in plan:
        _, _, start, stop, _ = case
        jobs.append(group_key("NASA", nasa_groups, case))
        cbers = CBERS if stop + SPAN >= utc("2019-12-29T14:34:00Z") else (CBERS[0], CBERS[3])
        jobs.append(group_key("INPE", cbers, case))
        if stop + SPAN >= earliest:
            jobs.append(group_key("EnMAP", enmap, case))
        intersects = tuple(sorted(name for name, (span,) in rgb.items()
                                  if start - SPAN <= utc(span[1]) and utc(span[0]) <= stop + SPAN))
        if intersects:
            jobs.append(group_key("Carbon Mapper", intersects, case))

    with ThreadPoolExecutor(max_workers=14) as pool:
        checks = {key: pool.submit(control, "NASA", (key,)) for key in nasa_groups}
        checks["EnMAP"] = pool.submit(control, "EnMAP", enmap)
        checks["Carbon Mapper"] = pool.submit(control, "Carbon Mapper", tuple(sorted(rgb)))
        for key in CBERS:
            checks[key] = pool.submit(control, "INPE", (key,))
        rows = list(pool.map(inspect, jobs))
        controls = {key: future.result() for key, future in checks.items()}

    summary, flagged = {}, []
    for source in ("NASA", "EnMAP", "Carbon Mapper", "INPE"):
        source_results = [(name, info) for name, key, info in rows if key == source]
        good = [(name, info) for name, info in source_results if "receipt" in info]
        all_hits = [(name, hit) for name, info in good for hit in info["intersections"]]
        by_collection = Counter()
        for _, info in good:
            by_collection.update(info["returned_by_collection"])
        summary[source] = dict(requests=len(source_results), success=len(good),
                               errors={name: info["error"] for name, info in source_results if "error" in info},
                               bytes=sum(info["receipt"]["bytes"] for _, info in good),
                               returned_by_collection=dict(by_collection),
                               unusable_geometry=sum(info["unusable_geometry"] for _, info in good),
                               exact_geometry_intersections=len(all_hits),
                               nominal_water_intersections=sum(hit["nominal_water_intersection_km2"] > 0
                                                               for _, hit in all_hits),
                               exact_time_nominal_water=sum(hit["nominal_water_intersection_km2"] > 0
                                                            and hit["nominal_overlap_raw_time_without_pad"]
                                                            for _, hit in all_hits))
        flagged.extend(dict(raw_parent=name, source=source, **hit) for name, hit in all_hits)
    return dict(parent_count=len(raw), parent_with_nominal_water=sum(not case[4].is_empty for case in plan),
                temporal_pad_seconds=int(SPAN.total_seconds()), nasa_collection_ids=list(nasa_groups),
                carbon_rgb_temporal_coverage=rgb, carbon_collection_receipt=carbon_retrieval,
                aviris_lookup=aviris_check, enmap_catalogue_start=iso(earliest), controls=controls,
                summary=summary, intersections=flagged,
                formal_independent_score=False, newly_reviewed_search_water_km2=0,
                optical_pixels_read=0, raw_radar_samples_read=0,
                per_query_receipts={f"{source}|{name}": info for name, source, info in rows})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(report, indent=2, allow_nan=False, sort_keys=True,
                                       ensure_ascii=False) + "\n").encode())
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
