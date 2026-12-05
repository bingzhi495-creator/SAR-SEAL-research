"""Search Syke FerryBox observations against fixed public Baltic RFInject catalogue geometry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path

import requests
from shapely import make_valid
from shapely.geometry import Point, Polygon, box
from shapely.ops import transform, unary_union


WFS = "https://geoserver2.ymparisto.fi/geoserver/algaline/wfs"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
BALTIC = box(9.6, 53.8, 30.5, 67)
SLC_EXAMPLES = {"5996", "44A7", "EB0C"}
PROPS = "time,lat,lon,vessel_speed,meta_vesselname,meta_point_gid,qa_quality_id"
NEAR = timedelta(seconds=180)


def iso(t):
    return t.isoformat().replace("+00:00", "Z")


def utc(text):
    t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def request_json(url, query, cap):
    err = None
    for proxy in (True, False):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                session.auth = lambda expected: expected
                with session.get(url, params=query, timeout=(6, 13), stream=True,
                                 headers={"Accept-Encoding": "identity"}) as response:
                    body = response.raw.read(cap + 1, decode_content=True)
                    out = {"url": url, "status": response.status_code,
                           "bytes": len(body), "sha256": sha256(body).hexdigest(),
                           "cap_exceeded": len(body) > cap,
                           "cmr_hits": response.headers.get("CMR-Hits")}
                    if response.status_code != 200 or len(body) > cap:
                        return None, out
                    try:
                        return json.loads(body), out
                    except ValueError:
                        return None, out | {"response_is_not_json": True}
        except requests.RequestException as exc:
            err = type(exc).__name__
    return None, {"url": url, "transport_error": err, "bytes": 0}


def sources(cache):
    rows = {k: v for f in sorted(cache.glob("cmr[0-9]*.json")) for k, v in json.loads(f.read_bytes()).items()}
    selected = []
    for name, row in rows.items():
        if not row.get("points"):
            continue
        polygon = make_valid(Polygon(max(row["points"], key=len)))
        if not polygon.intersects(BALTIC):
            continue
        start, stop = (datetime.strptime(s, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                       for s in name.split("_")[5:7])
        selected.append((name, start, stop, polygon))
    crosscheck = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
    extra = [make_valid(Polygon(r["GeoFootprint"]["coordinates"][0])) for r in crosscheck]
    if any(x.intersects(BALTIC) for x in extra):
        raise ValueError("Standalone Copernicus mother unexpectedly intersects Baltic screen")
    return len(rows), len(extra), sorted(selected)


def geographic_clip(bounds):
    w, s, e, n = bounds
    return f" AND lon BETWEEN {w:.8f} AND {e:.8f} AND lat BETWEEN {s:.8f} AND {n:.8f}"


def read_ferry(start, stop, clip="", maximum=180):
    rule = f"time DURING {iso(start)}/{iso(stop)} AND parameter_name='sotemp'" + clip
    q = {"service": "WFS", "version": "2.0.0", "request": "GetFeature",
         "typeNames": "algaline:transect_measurements", "outputFormat": "application/json",
         "cql_filter": rule, "count": maximum, "propertyName": PROPS}
    reply, info = request_json(WFS, q, 150_000)
    proof = info | {"start_utc": iso(start), "stop_utc": iso(stop), "value_parameter": "sotemp",
                    "coordinate_filter_present": bool(clip)}
    if not reply or reply.get("type") != "FeatureCollection":
        return None, proof
    values = {}
    for member in reply["features"]:
        f = member["properties"]
        lat, lon, clock = f["lat"], f["lon"], f["time"]
        if lat is None or lon is None or clock is None:
            continue
        stamp = utc(clock)
        if not start <= stamp <= stop:
            raise ValueError("Out-of-range time in filtered WFS")
        point = Point(float(lon), float(lat))
        if not (-180 <= point.x <= 180 and -90 <= point.y <= 90):
            continue
        gid = f["meta_point_gid"] or (f["meta_vesselname"], stamp, point.wkt)
        values[gid] = (gid, stamp, point, f["meta_vesselname"], str(f["qa_quality_id"]) == "174118")
    return list(values.values()), proof | {"returned_rows": len(reply["features"]),
                                           "fixed_limit_reached": len(reply["features"]) >= maximum}


def xy(x, y, origin, sx):
    return (x - origin.x) * sx, (y - origin.y) * 111.2


def nearest_km(area, points):
    if not points:
        return None
    origin = area.centroid
    transform_to_km = partial(xy, origin=origin, sx=111.2 * math.cos(math.radians(origin.y)))
    plane = transform(transform_to_km, area)
    return round(min(plane.distance(Point(*transform_to_km(p.x, p.y))) for p in points), 4)


def summarize(area, observations, early, late):
    if observations is None:
        return None
    inside = [q for q in observations if area.covers(q[2])]
    return {"distinct_navigation_measurements": len(observations),
            "quality_good_temperature_measurements": sum(q[4] for q in observations),
            "reported_platforms": len({q[3] for q in observations}),
            "inside_polygon_ever_in_query": len(inside),
            "inside_polygon_during_nominal_acquisition": sum(early <= q[1] <= late for q in inside),
            "nearest_observed_point_approx_km": nearest_km(area, [q[2] for q in observations])}


def one_scene(scene):
    name, start, stop, area = scene
    near, near_proof = read_ferry(start - NEAR, stop + NEAR)
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    day_rows, day_proof = read_ferry(day, day + timedelta(days=1) - timedelta(microseconds=1),
                                      geographic_clip(area.bounds))
    return name, {"product": name, "nominal_product_window_utc": [iso(start), iso(stop)],
                  "near_global": near_proof | {"counts": summarize(area, near, start, stop)},
                  "whole_day_in_product_bounding_box": day_proof |
                    {"counts": summarize(area, day_rows, start, stop)}}, near


def bursts_check(scene, observations):
    name, start, stop, parent = scene
    orbit, take = name.split("_")[7:9]
    w, s, e, n = parent.bounds
    q = {"collection_concept_id": "C2709161906-ASF", "page_size": 170,
         "granule_ur": "S1*_VV_*-BURST", "options[granule_ur][pattern]": "true",
         "temporal": iso(start - timedelta(seconds=3)) + "," + iso(stop + timedelta(seconds=3)),
         "bounding_box": ",".join(map(str, (w - 1.8, s - 1.2, e + 1.8, n + 1.2)))}
    d, proof = request_json(CMR, q, 575_000)
    if d is None or observations is None:
        return proof | {"applicable_count": None}
    entries = d["feed"]["entry"]
    if proof.get("cmr_hits") is None or len(entries) != int(proof["cmr_hits"]):
        return proof | {"applicable_count": None, "catalogue_limit_reached": True}
    registered = []
    seen = set()
    for row in entries:
        if not any(f"_{orbit}_{take}_" in entry.get("href", "") for entry in row.get("links", [])):
            continue
        polygons = []
        for group in row.get("polygons", []):
            for string in group:
                coords = list(map(float, string.split()))
                polygons.append(make_valid(Polygon(zip(coords[1::2], coords[::2]))))
        if not polygons:
            continue
        shape = unary_union(polygons)
        a, b = utc(row["time_start"]), utc(row["time_end"])
        key = (a, b, shape.wkb)
        if key not in seen:
            seen.add(key)
            registered.append((a, b, shape))
    if not registered:
        return proof | {"applicable_count": 0, "receipt_is_not_a_closed_footprint": True}
    region = unary_union([x[2] for x in registered])
    return proof | {"applicable_count": len(registered),
                    "ferry_near_points_inside_any_burst": sum(region.covers(x[2]) for x in observations),
                    "ferry_near_points_inside_burst_at_recorded_time":
                        sum(any(a <= x[1] <= b and p.covers(x[2]) for a, b, p in registered) for x in observations),
                    "nearest_ferry_position_to_nominal_burst_union_approx_km":
                        nearest_km(region, [x[2] for x in observations])}


def positive_control(records, all_near):
    name = next(x for x in records if x.endswith("5996"))
    gid, instant, p, _, _ = all_near[name][len(all_near[name]) // 2]
    d = .02
    nearby, proof = read_ferry(instant - timedelta(seconds=5), instant + timedelta(seconds=5),
                               geographic_clip((p.x - d, p.y - d, p.x + d, p.y + d)), 12)
    return proof | {"expected_off_scene_measurement_recovered": any(q[0] == gid for q in (nearby or []))}


def run(cache):
    raw_count, standalone, selected = sources(cache)
    with ThreadPoolExecutor(max_workers=7) as pool:
        checked = list(pool.map(one_scene, selected))
    receipts = {k: v for k, v, _ in checked}
    near = {k: p for k, _, p in checked}
    with ThreadPoolExecutor(max_workers=4) as pool:
        control = pool.submit(positive_control, receipts, near)
        jobs = {s[0]: pool.submit(bursts_check, s, near[s[0]]) for s in selected if s[0][-4:] in SLC_EXAMPLES}
        for key, f in jobs.items():
            receipts[key]["selected_same_orbit_slc_bursts"] = f.result()
        checked_control = control.result()
    return {"public_raw_mother_catalogue_items": raw_count + standalone,
            "selected_mothers": len(selected), "near_time_half_padding_seconds": NEAR.total_seconds(),
            "ferry_positions_and_identifiers_preserved": False, "raw_waveforms_read": False,
            "positive_time_and_geometry_filter_control": checked_control,
            "verified": list(receipts.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_public_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    content = run(args.ordinary_public_catalogue_cache)
    args.output.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
