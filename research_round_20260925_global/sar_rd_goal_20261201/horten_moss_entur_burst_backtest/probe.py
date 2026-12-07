"""Join official Horten–Moss quay references, IW bursts and actual ferry records."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import requests
from shapely.geometry import LineString, Point, Polygon, shape

CAT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
ENTUR = "https://api.entur.io/realtime/invalid-et/graphql"
JP = "https://api.entur.io/journey-planner/v3/graphql"
DL = "https://download.dataspace.copernicus.eu/odata/v1/Products"
BOX = "10.47,59.40,10.67,59.44"
DAYS = ("2026-12-05", "2026-12-06")
WINDOWS = {
    "015447": ("2026-12-05T05:46:56Z", "2026-12-05T05:47:58Z"),
    "015480": ("2026-12-05T17:01:23Z", "2026-12-05T17:02:24Z"),
    "00B1EC": ("2026-12-06T05:38:56Z", "2026-12-06T05:39:58Z"),
    "00B231": ("2026-12-06T16:53:17Z", "2026-12-06T16:54:18Z"),
}
OP = {"codespaceID": "BFO", "lineID": "BFO:Line:364ee089-185b-4d84-93a2-2b5b9eed4edb"}
JP_QUERY = """query J($keys:[String!]!){
 stopPlaces(ids:$keys){id name longitude latitude quays{id name longitude latitude}
  estimatedCalls(numberOfDepartures:12,timeRange:14400){serviceJourney{line{id publicCode}}}}
}"""
INDEX = """query I($codespaceID:String,$lineID:String,$serviceDate:Date){
 estimatedVehicleJourneyKeysForCodespaceAndLine(codespaceID:$codespaceID,
 lineID:$lineID,serviceDate:$serviceDate){
 datedServiceJourneyID{datedServiceJourneyID serviceJourneyID}
 firstAimedDeparture numberOfUpdates}
}"""
CALLS = """query J($codespaceID:String!,$lineID:String!,$datedServiceJourneyID:String!){
 estimatedVehicleJourneys(codespaceID:$codespaceID,lineID:$lineID,
 datedServiceJourneyID:$datedServiceJourneyID){
 isValid isCancelled recordedCalls{quayRef actualArrivalTime actualDepartureTime
 invalidArrival invalidDeparture cancelled}}
}"""
DAY = """query D($serviceDate:Date){allCodespaces(serviceDate:$serviceDate){ID numberOfUpdates}}"""


def clock(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def read(url, params=None, query=None, variables=None, range_read=False):
    headers = {"Accept-Encoding": "identity"}
    limit = 384 * 1024
    if range_read:
        headers["Range"] = "bytes=0-255"
        limit = 256
    body = {"query": query, "variables": variables} if query else None
    for attempt in range(2):
        try:
            with requests.Session() as session:
                session.auth = lambda request: request
                with session.request("POST" if query else "GET", url, params=params, json=body,
                                     timeout=(6, 12), stream=True, allow_redirects=False,
                                     headers=headers) as response:
                    payload = response.raw.read(limit if range_read else limit + 1,
                                                decode_content=True)
                    assert len(payload) <= limit
                    meta = {"url": response.url, "status": response.status_code,
                            "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
                            "content_type": response.headers.get("Content-Type")}
                    if range_read:
                        return meta | {"requested_range": headers["Range"],
                                       "content_range": response.headers.get("Content-Range")}, None
                    response.raise_for_status()
                    value = json.loads(payload)
                    assert not value.get("errors")
                    return meta, value
        except requests.RequestException:
            if attempt == 1:
                raise


def stops():
    meta, doc = read(JP, query=JP_QUERY, variables={
            "keys": ["NSR:StopPlace:58092", "NSR:StopPlace:58374"]})
    station_rows = doc["data"]["stopPlaces"]
    assert len(station_rows) == 2
    lines = {x["serviceJourney"]["line"]["id"] for s in station_rows for x in s["estimatedCalls"]}
    assert OP["lineID"] in lines
    return meta, {s["name"].split()[0]: {k: s[k] for k in ("id", "longitude", "latitude", "quays")}
                  for s in station_rows}


def radar(section):
    take, (start, end) = section
    x1, y1, x2, y2 = BOX.split(",")
    ring = f"{x1} {y1},{x2} {y1},{x2} {y2},{x1} {y2},{x1} {y1}"
    p = {"$filter": "Collection/Name eq 'SENTINEL-1' and "
         "(startswith(Name,'S1C_IW_RAW') or startswith(Name,'S1D_IW_RAW')) and "
         f"contains(Name,'_{take}_') and ContentDate/Start ge {start[:10]}T00:00:00Z and "
         f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({ring}))')",
         "$select":"Name,Id,Online,ContentDate,GeoFootprint", "$top":20}
    cat, cdse = read(CAT, params=p)
    assert not cdse.get("@odata.nextLink")
    burst_meta, bursts = read(CMR, params={"collection_concept_id": "C2709161906-ASF",
                                    "bounding_box": BOX, "temporal": start + "," + end,
                                    "page_size": 30})
    assert len(bursts["items"]) < 30
    return take, (cat, cdse["value"], burst_meta, bursts["items"])


def events_index(day):
    day_meta, d = read(ENTUR, query=DAY, variables={"serviceDate": day})
    operator, = [r for r in d["data"]["allCodespaces"] if r["ID"] == OP["codespaceID"]]
    meta, v = read(ENTUR, query=INDEX, variables=OP | {"serviceDate": day})
    src = v["data"]["estimatedVehicleJourneyKeysForCodespaceAndLine"]
    local = [r for r in src if any(abs((clock(r["firstAimedDeparture"]) - clock(start))
             .total_seconds()) <= 60 * 60 for start, _ in WINDOWS.values() if start.startswith(day))]
    return day, ({"index": meta, "operator": day_meta | operator, "index_journeys": len(src),
                  "selected_journeys": len(local)}, local)


def actual(task):
    day, row = task
    ids = row["datedServiceJourneyID"]
    jid = ids["datedServiceJourneyID"] or f"{day}:{ids['serviceJourneyID']}"
    meta, data = read(ENTUR, query=CALLS, variables=OP | {"datedServiceJourneyID": jid})
    updates = data["data"]["estimatedVehicleJourneys"]
    events = set()
    for item in updates:
        if not item["isValid"] or item["isCancelled"]:
            continue
        for call in item.get("recordedCalls") or []:
            if call["cancelled"] or not call["quayRef"]:
                continue
            for label, key, flag in (("arrival", "actualArrivalTime", "invalidArrival"),
                                     ("departure", "actualDepartureTime", "invalidDeparture")):
                if call[key] and not call[flag]:
                    events.add((call["quayRef"], label, clock(call[key])))
    return day, len(updates), meta, events


def burst_records(take_rows, quays):
    output = {}
    for take, (catalogue, parents, burst_meta, records) in take_rows:
        grouped = {}
        for row in records:
            u = row["umm"]
            name = u["GranuleUR"]
            key = name.replace("_VV_", "_DUAL_").replace("_VH_", "_DUAL_")
            t = u["TemporalExtent"]["RangeDateTime"]
            start, end = map(clock, (t["BeginningDateTime"], t["EndingDateTime"]))
            geom = u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
            p = [Polygon([(r["Longitude"],r["Latitude"]) for r in z["Boundary"]["Points"]])
                 for z in geom]
            seen = {q for q, (_, x, y) in quays.items() if any(poly.covers(Point(x,y)) for poly in p)}
            if not seen:
                continue
            if key not in grouped:
                grouped[key] = t | {"points": sorted(seen), "concepts": [], "polygons": p}
            assert set(grouped[key]["points"]) == seen
            assert all(grouped[key][f] == t[f] for f in t)
            grouped[key]["concepts"].append({"granule": name, "id": row["meta"]["concept-id"]})
        for b in grouped.values():
            start, end = map(clock, (b["BeginningDateTime"], b["EndingDateTime"]))
            b["parents"] = []
            for r in parents:
                ps, pe = map(clock, (r["ContentDate"]["Start"],r["ContentDate"]["End"]))
                geo = shape(r["GeoFootprint"])
                dates_match = ps <= start <= end <= pe
                if not dates_match:
                    continue
                test = [i for i in b["points"] if geo.covers(Point(quays[i][1:]))]
                if test:
                    b["parents"].append({"name": r["Name"], "id": r["Id"], "quays": test})
            assert b["parents"]
        output[take] = {"cdse": catalogue, "burst_query": burst_meta, "records": list(grouped.values())}
    return output


def audit_events(records, quays, events):
    for row in records.values():
        for b in row["records"]:
            start, end = map(clock, (b["BeginningDateTime"],b["EndingDateTime"]))
            matching = [r[3] for r in events if r[0] == start.date().isoformat()]
            brackets = defaultdict(list)
            near = []
            inside = 0
            for journey in matching:
                arrival = [(q,t) for q,k,t in journey if k=="arrival" and q in quays]
                departure = [(q,t) for q,k,t in journey if k=="departure" and q in quays]
                # One valid observation per field avoids granting a revised clock a second vote.
                for q,k,t in journey:
                    if q not in b["points"]:
                        continue
                    delta = ((t-start).total_seconds() if t < start else
                             (t-end).total_seconds() if t > end else 0.0)
                    near.append((delta, quays[q][0], k))
                    inside += int(delta == 0.0)
                if len(arrival) != 1 or len(departure) != 1:
                    continue
                (a,ta),(d,td) = arrival[0], departure[0]
                if a == d and a in b["points"] and ta <= start <= end <= td:
                    brackets["same_quay_actual_occupancy_s"].append((td-ta).total_seconds())
                if (quays[a][0] != quays[d][0] and d in b["points"] and a in b["points"]
                    and td <= start <= end <= ta):
                    path = LineString([quays[d][1:], quays[a][1:]])
                    edge = any(p.covers(path) for p in b["polygons"])
                    t0,t1=(start-td).total_seconds(),(ta-end).total_seconds()
                    brackets["actual_two_endpoint_crossing"].append({
                        "direction": [quays[d][0], quays[a][0]],
                        "lower_margin_s": round(t0, 6), "upper_margin_s": round(t1, 6),
                        "endpoint_chord_in_one_burst_polygon": edge})
            n = min(near,key=lambda x:abs(x[0]),default=None)
            b["closest_actual_event"] = {"signed_offset_s":round(n[0],6),
                "terminal":n[1], "kind":n[2]} if n else None
            b["inside_event_count"] = inside
            b["brackets"] = dict(brackets)
            del b["polygons"]


def asset(parent):
    name, pid = parent["name"], parent["id"]
    url = f"{DL}({pid})/Nodes({name})/Nodes"
    m,j = read(url)
    nodes = j["result"]
    paths = {}
    for pol in ("vv","vh"):
        node = next(n for n in nodes if f"-raw-s-{pol}-" in n["Name"] and
                    n["Name"].endswith("-" + name.split("_")[-2].lower() + ".dat"))
        paths[pol] = read(node["Nodes"]["uri"].removesuffix("/Nodes") + "/$value",range_read=True)[0]
    return {"source_product": name, "nodes": m, "scientific_ranges": paths}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=10) as pool:
        station_future = pool.submit(stops)
        radar_q = pool.map(radar, WINDOWS.items())
        day_q = pool.map(events_index, DAYS)
        station_response, stations = station_future.result()
        quays = {q["id"]: (key, q["longitude"],q["latitude"])
                 for key, station in stations.items() for q in station["quays"]}
        day_reads = dict(day_q)
        events = list(pool.map(actual, [(day, row) for day,v in day_reads.items() for row in v[1]]))
        records = burst_records(list(radar_q),quays)
        audit_events(records,quays,events)
        available = {p["name"]: p for v in records.values() for b in v["records"]
                     for p in b["parents"]}
        targets = sorted(available.values(),key=lambda p:p["name"])
        native = list(pool.map(asset,targets))
    aggregate = {"journeys":len(events),"updates":sum(e[1] for e in events),
                 "bytes":sum(e[2]["bytes"] for e in events),
                 "valid_quay_events":sum(len(e[3]) for e in events)}
    nbytes = sum(r["bytes"] for f in native for r in f["scientific_ranges"].values()
                 if r["status"] in (206, 200) and not (r["content_type"] or "")
                 .startswith(("text/", "application/json")))
    output = {"official_station_lookup":station_response,"quays":stations,"route":OP,
              "official_radar_and_aggregate_matches":records,
              "bounded_anonymous_raw_requests":native,"entur_journey_indices":{
              day:value[0] for day,value in day_reads.items()},
              "entur_operational_aggregate":aggregate,
              "anonymous_science_bytes":nbytes,"independently_scoreable_water_km2":0}
    args.output.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
