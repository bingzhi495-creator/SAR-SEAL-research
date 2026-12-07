"""Recheck anonymous AIS positives for the two publicly corroborated civil ferry bursts."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import requests
from shapely.geometry import Point, Polygon

KYST = "https://kystdatahuset.kystverket.no/ws"
ENTUR_VM = "https://api.entur.io/realtime/v1/rest/vm"
ENTUR_ARCHIVE_JS = "https://realtime-archive.entur.org/assets/index-eae115f3.js"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
BOX = "10.480,59.405,10.667,59.440"
QUERIES = {"015480": ("202612051645", "202612051722"),
           "00B231": ("202612061630", "202612061719")}
MEAN_EARTH_RADIUS_M = 6_371_008.8


def fetch(url, *, body=None, params=None, limit=384_000, headers=None, prefix_only=False):
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.request("POST" if body is not None else "GET", url, json=body, params=params,
                             timeout=(7, 14), headers=headers, allow_redirects=False,
                             stream=True) as response:
            data = response.raw.read(limit if prefix_only else limit + 1, decode_content=True)
            assert len(data) <= limit
            meta = {"source": response.url, "http": response.status_code,
                    "bytes": len(data), "sha256": sha256(data).hexdigest(),
                    "content_type": response.headers.get("Content-Type")}
            if response.headers.get("X-Migration-Notes"):
                meta["provider_documents_ais_track_vertices"] = "derived from AIS tracks" in                     response.headers["X-Migration-Notes"]
            return meta, data


def dt(s):
    val = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return val if val.tzinfo else val.replace(tzinfo=timezone.utc)


def distance(a, b):
    x, y = map(radians, a)
    u, v = map(radians, b)
    hav = sin((v-y)/2)**2 + cos(y)*cos(v)*sin((u-x)/2)**2
    return 2*MEAN_EARTH_RADIUS_M*asin(min(1, sqrt(hav)))


def interpolate(first, last, proportion):
    return tuple(a + (b-a)*proportion for a,b in zip(first,last))


def kyst(task):
    key, (a,b) = task
    payload = {"bbox": BOX, "start": a, "end": b, "minSpeed": -1.0}
    meta, data = fetch(KYST+"/api/ais/positions/within-bbox-time", body=payload, limit=400_000)
    j = json.loads(data)
    assert meta["http"] == 200 and j["success"] and j["data"]
    tracks = defaultdict(list)
    for row in j["data"]:
        assert len(row) >= 4 and isinstance(row[0],int)
        tracks[row[0]].append((dt(row[1]), tuple(row[2:4])))
    for t in tracks.values():
        t.sort()
    return key, (meta | {"parameters": payload, "position_rows_received": len(j["data"]),
                         "distinct_anonymous_keys_in_box": len(tracks)}, dict(tracks))


def polygons(concept_id):
    meta, data = fetch(CMR, params={"concept_id": concept_id}, limit=14_000)
    assert meta["http"] == 200
    item, = json.loads(data)["items"]
    assert item["meta"]["concept-id"] == concept_id
    geom = item["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    return meta, [Polygon([(v["Longitude"],v["Latitude"]) for v in p["Boundary"]["Points"]])
                  for p in geom]


def pick_candidates(tracks, begin, end, dep_quays, arr_quays, margin, meters):
    approved = []
    for key, track in tracks.items():
        samples = []
        for clock, quays in ((begin, dep_quays), (end, arr_quays)):
            nearest = min(((distance(point, quay), abs((time-clock).total_seconds()))
                          for time, point in track if abs((time-clock).total_seconds()) <= margin
                          for quay in quays), default=(float("inf"), float("inf")))
            samples.append(nearest)
        if all(p[0] <= meters for p in samples):
            approved.append((key, samples))
    return approved


def inspect_burst(burst, coast, tracks, places):
    start, end = dt(burst["BeginningDateTime"]),dt(burst["EndingDateTime"])
    mid = start + (end-start)/2
    rows = []
    matched = set()
    for trip in burst["brackets"]["actual_two_endpoint_crossing"]:
        directions = trip["direction"]
        begin = start - timedelta(seconds=trip["lower_margin_s"])
        finish = end + timedelta(seconds=trip["upper_margin_s"])
        dep, arr = (places[d] for d in directions)
        opts = pick_candidates(tracks, begin, finish, dep, arr, 90, 350)
        key, samples = opts[0] if len(opts) == 1 else (None, None)
        result = {"direction": directions, "matches_at_90s_350m": len(opts),
                  "alternate_time_distance_gate_counts": {
                      f"{t}s_{m}m": len(pick_candidates(tracks, begin, finish, dep, arr,t,m))
                      for t,m in ((30,120),(60,120),(90,120),(90,200),(120,350),(150,500))}
                 }
        if key is not None:
            matched.add(key)
            track = tracks[key]
            before = max((x for x in track if x[0] < start),default=None)
            after = min((x for x in track if x[0] > end),default=None)
            assert before and after and after[0] > before[0]
            first, last = before[1], after[1]
            segment = distance(first,last)
            gap = (after[0]-before[0]).total_seconds()
            ratio = (mid-before[0]).total_seconds()/gap
            x,y = interpolate(first,last,ratio)
            # A local leave-one-out residual on surrounding fixes serves as a sensitivity
            # diagnostic. It is not a calibrated positional accuracy or error bound.
            event_points=[(epoch, location) for epoch, location in track
                          if abs((epoch-mid).total_seconds()) <= 45]
            trials=[]
            for a,b,c in zip(event_points,event_points[1:],event_points[2:]):
                elapsed=(c[0]-a[0]).total_seconds()
                if elapsed <= 0 or elapsed > 20:
                    continue
                u,v=interpolate(a[1],c[1],(b[0]-a[0]).total_seconds()/elapsed)
                trials.append(distance((u,v),b[1]))
            result.update({"endpoint_distances_m":[round(p[0],3) for p in samples],
                           "endpoint_abs_time_offsets_s":[round(p[1],6) for p in samples],
                           "before_burst_s":round((start-before[0]).total_seconds(),6),
                           "after_burst_s":round((after[0]-end).total_seconds(),6),
                           "two_fix_gap_s":round(gap,6),
                           "direct_fixes_inside_burst_count":sum(start<=a<=end for a,_ in track),
                           "bounding_fix_separation_m":round(segment,3),
                           "segmented_average_speed_mps":round(segment/gap,3),
                           "midpoint_distance_to_bounding_fixes_m":[round(distance((x,y),p),3)
                                                                    for p in (first,last)],
                           "before_after_and_midpoint_in_vv_and_vh_geometry":
                               all(any(poly.covers(Point(p)) for poly in pol)
                                   for p in (first,last,(x,y)) for pol in coast),
                           "neighboring_leave_one_out_trials":len(trials),
                           "neighboring_leave_one_out_max_m":round(max(trials),3) if trials else None})
        rows.append(result)
    return {"preserved_burst_clocks":[burst["BeginningDateTime"],burst["EndingDateTime"]],
            "parent_products": [p["name"] for p in burst["parents"]],
            "official_burst_concepts": burst["concepts"], "trip_matching": rows,
            "positive_distinct_anonymous_track_count": len(matched)}


def entur_archive():
    meta, data = fetch(ENTUR_ARCHIVE_JS,limit=700_000)
    assert meta["http"] == 200
    return meta | {"markers": {s:s.encode() in data for s in
        ("estimatedVehicleJourneys","vehiclePositions","VehicleMonitoring","VehicleLocation","siriVM")}}


def entur_live():
    try:
        meta, data = fetch(ENTUR_VM,params={"datasetId":"BFO"},limit=64_000,prefix_only=True,
                          headers={"ET-Client-Name":"civil-sar-research-public"})
        return meta | {"is_xml":data.lstrip().startswith(b"<"),
                       "vehicle_monitoring_marker_in_prefix":b"VehicleMonitoring" in data}
    except requests.RequestException as error:
        return {"url":ENTUR_VM,"condition":type(error).__name__}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("prior",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    prior_bytes=args.prior.read_bytes()
    h=json.loads(prior_bytes)
    quays={key:[(q["longitude"],q["latitude"]) for q in value["quays"]]
           for key,value in h["quays"].items()}
    radar={k:h["official_radar_and_aggregate_matches"][k]["records"][0] for k in QUERIES}
    with ThreadPoolExecutor(max_workers=8) as e:
        specs=e.submit(fetch,KYST+"/swagger/v1/swagger.json",limit=700_000)
        archive=e.submit(entur_archive)
        live=e.submit(entur_live)
        raw=e.map(kyst,QUERIES.items())
        cc={c["id"]:e.submit(polygons,c["id"]) for v in radar.values() for c in v["concepts"]}
        aq=dict(raw)
        docs,data=specs.result()
        query=json.loads(data)["paths"]["/api/ais/positions/within-bbox-time"]["post"]
        notes=query["description"]
        docs.update(positions_are_ais_track_vertices="derived from AIS tracks" in notes,
                    nonpublic_ships_hidden="Non-public ships are hidden" in notes)
        scans={}
        for key,b in radar.items():
            coast= [cc[concept["id"]].result() for concept in b["concepts"]]
            read,tracks=aq[key]
            scans[key]={"ais":read,"burst_geometries_read":[c[0] for c in coast],
                        "result":inspect_burst(b,[c[1] for c in coast],tracks,quays)}
        archive_meta,live_meta=archive.result(),live.result()
    output={"kystverket_official_openapi":docs,"entur_public_archive_frontend":archive_meta,
            "entur_live_vm_control":live_meta,"prior_ordinary_receipt_sha256":sha256(prior_bytes).hexdigest(),
            "scans":scans,"new_native_raw_science_bytes":0,"new_independently_scoreable_water_km2":0}
    args.destination.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
