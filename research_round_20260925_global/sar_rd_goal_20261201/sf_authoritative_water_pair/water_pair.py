"""Replay the public Umbra/NOAA pair with independent shoreline polygons in memory."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pyarrow.parquet as pq
import requests
import shapely
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
sys.path.insert(0, str(ROOT_DIR / "independent_open_pair_novel"))
from boston_pair import aggregate, get, radar_identity
from sf_pair import COLUMNS, FETCH, H3, ROOT, SCENES


CASE_NAMES = ("sf_dec05", "sf_dec06")
WATER = {
    "california_cusp": (
        "https://services3.arcgis.com/uknczv4rpevve42E/ArcGIS/rest/services/"
        "California_Cartographic_Coastal_Polygons/FeatureServer/31/query",
        "1=1",
        "OBJECTID,OFFSHORE",
    ),
    "usgs_nhdplus_hr": (
        "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/8/query",
        "ftype IN (445,460)",
        "objectid,ftype",
    ),
}
WATER_BYTES = 4 * 1024**2
SIMPLIFY_DEGREES = 0.00003
SEARCH = (-122.449, 37.749, -122.365, 37.815)
UTM_ZONE = 10
INSET_METRES = 20
utm = runpy.run_path(str(ROOT_DIR / "west_seed_consensus" / "early_reference.py"))["utm"]


def projected(geometry):
    def coordinates(lon, lat):
        output = utm(np.asarray(lon), np.asarray(lat), UTM_ZONE)
        return output[..., 0], output[..., 1]

    return transform(coordinates, geometry)


class WaterMask:
    """Use the shared reference evaluator with water represented in projected metres."""

    def __init__(self, geometry):
        self.geometry = geometry

    def covers(self, point):
        return self.geometry.covers(projected(point))


def area_km2(geometry):
    return round(geometry.area / 1_000_000, 6)


def portal(url, cap, query):
    raw = get(url, cap, query)
    doc = json.loads(raw)
    if "error" in doc or doc.get("exceededTransferLimit") or doc.get("properties", {}).get("exceededTransferLimit"):
        raise ValueError("Incomplete published shoreline response")
    return doc, len(raw), sha256(raw).hexdigest()


def mapped_water(item):
    name, (url, where, fields) = item
    query = dict(where=where, geometry=",".join(map(str, SEARCH)), geometryType="esriGeometryEnvelope",
                 inSR=4326, spatialRel="esriSpatialRelIntersects")
    record = dict(query_url=url, bounds_wgs84=SEARCH, category_filter=where, fields=fields)
    try:
        id_doc, id_bytes, id_digest = portal(url, 32_768, dict(query, f="json", returnIdsOnly="true"))
        ids = tuple(sorted(id_doc["objectIds"]))
        if not 0 < len(ids) <= 6 or len(set(ids)) != len(ids):
            raise ValueError("Unexpected exact ID set")
        record.update(id_response_bytes=id_bytes, id_response_sha256=id_digest, polygon_count=len(ids))
        geom_doc, geom_bytes, geom_digest = portal(
            url, WATER_BYTES, dict(f="geojson", where=where, objectIds=",".join(map(str, ids)), outSR=4326,
                                   outFields=fields, returnGeometry="true", geometryPrecision=6,
                                   maxAllowableOffset=SIMPLIFY_DEGREES),
        )
        if geom_doc["type"] != "FeatureCollection":
            raise ValueError("Expected a GeoJSON feature collection")
        features = geom_doc["features"]
        if sorted(int(row["id"]) for row in features) != list(ids):
            raise ValueError("Geometry ID list mismatch")
        names = {key.lower(): key for key in features[0]["properties"]}
        label = names["offshore" if name == "california_cusp" else "ftype"]
        categories = sorted({str(row["properties"][label]) for row in features})
        if name == "usgs_nhdplus_hr" and not set(categories) <= {"445", "460"}:
            raise ValueError("Invalid USGS water category")
        water_features = [row for row in features if name != "california_cusp" or row["properties"][label] == "bay"]
        clipped = [shapely.make_valid(shape(row["geometry"])).intersection(box(*SEARCH)) for row in water_features]
        if not clipped:
            raise ValueError("The exact response has no explicitly classified water")
        if any(geometry.is_empty for geometry in clipped):
            raise ValueError("The water query returned an out-of-scope polygon")
        wet = projected(unary_union(clipped))
        interior = wet.buffer(-INSET_METRES)
        if not wet.is_valid or not (wet.area > interior.area > 0):
            raise ValueError("Invalid mapped water or inward shoreline buffer")
        record.update(state="verified", geometry_response_bytes=geom_bytes, geometry_response_sha256=geom_digest,
                      category_values=categories, approved_polygon_count=len(water_features),
                      retained_category="OFFSHORE=bay" if name == "california_cusp" else where,
                      simplification_degrees=SIMPLIFY_DEGREES)
        print(name, record["state"], len(ids), geom_bytes, flush=True)
        return name, record, wet, interior
    except (KeyError, ValueError, OSError, requests.RequestException) as exc:
        record.update(state="unverified", failure_type=type(exc).__name__)
        print(name, record["state"], type(exc).__name__, flush=True)
        return name, record, None, None


def read_pass(name):
    job, stem = SCENES[name]
    outline, interval, radar = radar_identity(ROOT + f"{job}/{stem}/{stem}")
    if not box(*SEARCH).covers(outline):
        raise ValueError("Mapped water request must fully contain each official outline")
    lo, hi = interval
    mid = lo + (hi - lo) / 2
    first = mid - timedelta(seconds=180)
    last = mid + timedelta(seconds=180)
    xmin, ymin, xmax, ymax = outline.buffer(0.018).bounds
    query = dict(path=H3, min_lng=xmin, min_lat=ymin, max_lng=xmax, max_lat=ymax, contain="overlap",
                 time_min=first.isoformat(), time_max=last.isoformat(), columns=COLUMNS)
    raw = get(FETCH, 180_000, query)
    table = pq.read_table(BytesIO(raw), columns=COLUMNS)
    tracks = defaultdict(set)
    rows = 0
    for row in table.to_pylist():
        now = row["BaseDateTime"]
        now = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
        if not first <= now <= last or any(row[key] is None for key in ("MMSI", "LAT", "LON")):
            continue
        rows += 1
        code = int(row["VesselType"]) if row["VesselType"] is not None else -1
        speed = float(row["SOG"]) if row["SOG"] is not None else 0.
        tracks[row["MMSI"]].add((now.timestamp(), float(row["LON"]), float(row["LAT"]), code, speed))
    reference = dict(source=FETCH, path=H3, response_sha256=sha256(raw).hexdigest(),
                     response_bytes=len(raw), valid_time_rows=rows, response_rows=table.num_rows,
                     window_utc=[first.isoformat(), last.isoformat()])
    print(name, radar["core_name"], rows, flush=True)
    return name, radar, outline, interval, reference, tracks


def evaluate(output):
    with ThreadPoolExecutor(max_workers=4) as pool:
        water = [pool.submit(mapped_water, item) for item in WATER.items()]
        passes = [pool.submit(read_pass, case) for case in CASE_NAMES]
        waters = [item.result() for item in water]
        results = [item.result() for item in passes]
    previous = json.loads((ROOT_DIR / "independent_open_pair_novel" / "sf_pair.json").read_text(encoding="utf-8"))
    result = dict(scored_rd=False, computed_pulse_illumination=False, saved_individual_positions=0,
                  saved_raw_geometry=0, water_easting_epsg=32610, shoreline_inset_metres=INSET_METRES,
                  water_sources={name: evidence for name, evidence, _, _ in waters}, passes={})
    for case, radar, outline, interval, reference, tracks in results:
        nominal = aggregate(tracks, outline, None, interval)
        if nominal != previous["scenes"][case]["refs"]:
            raise ValueError("Nominal NOAA reference counts must exactly replay the certified record")
        mapped = {}
        scene = projected(outline)
        projections = {name: (wet, interior) for name, _, wet, interior in waters if wet is not None}
        if len(projections) == 2:
            left, right = projections.values()
            projections["intersection_of_both_sources"] = (left[0].intersection(right[0]), left[1].intersection(right[1]))
        for name, (wet, interior) in projections.items():
            mapped[name] = dict(common_water_km2=area_km2(wet.intersection(scene)),
                                common_water_20m_inset_km2=area_km2(interior.intersection(scene)),
                                chart_water_refs=aggregate(tracks, outline, WaterMask(wet), interval),
                                inset_water_refs=aggregate(tracks, outline, WaterMask(interior), interval))
        result["passes"][case] = dict(core=radar["core_name"], public_cphd=radar["cphd"],
                                      pulse_interval_utc=radar["tx_ref_times_utc"][::2],
                                      nominal_area_km2=area_km2(scene), ais=reference,
                                      nominal_reference=nominal, mapped_water=mapped)
        print(case, nominal["tight_union"]["civil"], {k: (v["common_water_km2"],
              v["common_water_20m_inset_km2"], v["inset_water_refs"]["tight_union"]["civil_water"])
              for k, v in mapped.items()}, flush=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
