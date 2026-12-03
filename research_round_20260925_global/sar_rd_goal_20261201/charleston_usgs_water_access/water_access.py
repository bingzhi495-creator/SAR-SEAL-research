"""Validate a bounded official USGS water-geometry alternative for Charleston."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import requests
from shapely import make_valid
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union

LAYER = "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/8/query"
BBOX = (-80.13, 32.66, -79.72, 32.95)
CATEGORY = "ftype IN (445,460)"
MAX_BYTES = 2_097_152
BATCH = 6
SIMPLIFY_DEGREES = 0.00003


def portal(**params):
    """Accept only a complete, bounded official JSON reply."""
    with requests.get(LAYER, params=params, stream=True, timeout=(7, 18)) as res:
        res.raise_for_status()
        body = bytearray()
        for work in res.iter_content(chunk_size=8192):
            if len(body) + len(work) > MAX_BYTES:
                raise ValueError("official geometry request exceeded its scoped byte limit")
            body.extend(work)
    reply = json.loads(body)
    if "error" in reply or reply.get("exceededTransferLimit"):
        raise ValueError("the government response lacks complete requested geometry")
    return reply, len(body)


def get_geometry():
    area = box(*BBOX)
    query = {"where": CATEGORY, "geometry": ",".join(str(x) for x in BBOX),
             "geometryType": "esriGeometryEnvelope", "inSR": 4326,
             "spatialRel": "esriSpatialRelIntersects"}
    listing, listing_bytes = portal(f="json", returnIdsOnly="true", **query)
    object_ids = sorted(listing["objectIds"])
    if not 0 < len(object_ids) <= 60:
        raise ValueError("Unexpected object count in the scoped Charleston search")
    chunks = [object_ids[i:i+BATCH] for i in range(0, len(object_ids), BATCH)]

    def get(ids):
        out, used = portal(f="geojson", where=CATEGORY, objectIds=",".join(map(str, ids)), outFields="objectid,ftype",
                           outSR=4326, returnGeometry="true", geometryPrecision=6,
                           maxAllowableOffset=SIMPLIFY_DEGREES)
        by_id = {int(item["id"]): item for item in out["features"]}
        if sorted(by_id) != ids:
            raise ValueError("a geometry page disagrees with the exact ID list")
        return [by_id[x] for x in ids], used

    with ThreadPoolExecutor(max_workers=2) as pool:
        pages = list(pool.map(get, chunks))
    bodies = {}
    for features, _ in pages:
        for item in features:
            label = int(item["properties"]["ftype"])
            clipped = make_valid(shape(item["geometry"])).intersection(area)
            if label not in (445,460) or clipped.is_empty:
                raise ValueError("a feature left the declared geometry or category")
            bodies.setdefault(label, []).append(clipped)
    geodesy = Path(__file__).resolve().parents[1] / "west_seed_consensus/early_reference.py"
    utm = runpy.run_path(str(geodesy))["utm"]

    def crs(lon, lat, *_):
        metres = utm(np.asarray(lon), np.asarray(lat), 17)
        return metres[..., 0], metres[..., 1]

    wet = transform(crs, unary_union([g for items in bodies.values() for g in items]))
    interior = wet.buffer(-20.)
    area_by_class = {str(k): round(transform(crs, unary_union(v)).area / 1e6, 6) for k,v in sorted(bodies.items())}
    if not wet.is_valid or not (wet.area > interior.area > 0.):
        raise ValueError("projected bounded water geometry or its inset is not valid")
    return {
        "official_layer": LAYER, "bounding_box_WGS84": list(BBOX), "ArcGIS_filter": CATEGORY,
        "ids_sha256": sha256(np.asarray(object_ids, dtype="<i8").tobytes()).hexdigest(),
        "feature_counts": {str(k): len(v) for k,v in sorted(bodies.items())},
        "listing_response_bytes": listing_bytes, "geometry_response_bytes": sum(size for _, size in pages),
        "requested_coordinate_simplification_degrees": SIMPLIFY_DEGREES,
        "georeference_for_area": 32617, "union_area_km2": round(wet.area / 1e6, 6),
        "class_area_km2": area_by_class, "interior_20m_area_km2": round(interior.area / 1e6, 6),
        "raw_geometry_written": False, "ais_and_radar_read": False,
    }


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a=p.parse_args()
    out=get_geometry()
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out))
