
"""Verify official port notices and aerial project dates against the measured Norway bursts."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from pyproj import Transformer
import requests
from shapely import from_wkb
from shapely.geometry import Point, Polygon, box


KYST = "https://kystdatahuset.kystverket.no/ws"
AERIAL = "https://backend-api.klienter-prod-k8s2.norgeibilder.no/projects"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.json"
BURSTS = {30:"G2893285837-ASF", 33:"G2893286673-ASF"}
TIME = {30:"2024-03-11T15:43:45.366371Z", 33:"2024-03-11T15:43:48.124656Z"}
TOWNS = {"Storekorsnes": ("Storekors", 2466853), "Lillebukt": ("Lillebukt", 2328358)}
REGION = (21.23, 69.88, 23.77, 70.48)
TARGET = "2024-03-11"
ASK_DAY = {"fromYear":2024, "toYear":2024, "fromMonth":3, "fromDay":11, "toMonth":3, "toDay":11}


def get(url, cap, params=None, payload=None):
    with requests.request("POST" if payload is not None else "GET", url, params=params, json=payload,
                          stream=True, auth=lambda r:r, timeout=(6, 15)) as response:
        response.raise_for_status()
        data = response.raw.read(cap + 1, decode_content=True)
        if len(data) > cap:
            raise ValueError("No complete response under declared limit")
        return json.loads(data), dict(url=url, status=response.status_code, bytes=len(data),
                                      sha256=sha256(data).hexdigest())


def bursts():
    out, proofs = {}, {}
    for group, name in BURSTS.items():
        doc, proof = get(ASF, 20_000, params={"concept_id":name})
        item, = doc["feed"]["entry"]
        polar, = item["polygons"]
        ring, = polar
        coords = list(map(float, ring.split()))
        out[group] = Polygon([(lon, lat) for lat, lon in zip(coords[::2], coords[1::2], strict=True)])
        if item["id"] != name or not out[group].is_valid:
            raise ValueError("Official burst identifier and footprint did not validate")
        proofs[group] = proof
    return out, proofs


def dock(town):
    query, registered = TOWNS[town]
    body, proof = get(KYST+"/api/location/free-text", 20_000, payload={"freeText":query})
    if not body["success"]:
        raise ValueError("Location search did not run")
    i, = [r for r in body["data"] if r["id"] == registered]
    return i, tuple(sorted(x["id"] for x in body["data"])), proof


def arrivals_departures(which, ids=None):
    if ids is None:
        url = KYST+f"/api/voyage/aggregated/{which}-by-day"
        body, proof = get(url, 620_000, payload=ASK_DAY)
        if not body["success"]:
            raise ValueError("SafeseaNet daily query did not run")
        data = body["data"]
        field = "a" if which == "arrivals" else "d"
        if any((x[field+"y"],x[field+"m"],x[field+"d"])!=(2024,3,11) for x in data):
            raise ValueError("Daily intended direction clock escaped target date")
        summary = {"location_codes_count":len({x[field+"lc"] for x in data if x.get(field+"lc")}),
                   "daily_schema_has_no_exact_eta_etd": all("eta" not in x and "etd" not in x for x in data)}
        return data, proof | summary
    payload = dict(locationIds=list(ids), fromYear=2024, toYear=2024)
    rows, proof = get(KYST+f"/api/voyage/{which}/for-locations", 570_000, payload=payload)
    if isinstance(rows,dict) and rows.get("success") is True:
        rows=rows.get("data")
    if not isinstance(rows,list):
        raise ValueError("Unexpected detailed voyage response")
    return rows, proof


def nt(value):
    return datetime.fromisoformat(value.replace("Z","+00:00")).astimezone(timezone.utc)


def schedule(town, groups, rows, dock_lonlat):
    aru, dep = rows["arrivals"][0], rows["departures"][0]
    a = [x for x in aru if x.get("eta") and x["eta"].startswith(TARGET)]
    b = [x for x in dep if x.get("etd") and x["etd"].startswith(TARGET)]
    a_keys = {(x["mmsino"], x["eta"]) for x in a if x.get("mmsino")}
    arrival_clocks = sorted({nt(t).isoformat() for _,t in a_keys})
    onward_clocks = set()
    for key, eta in a_keys:
        next_clock = min([nt(x["etd"]) for x in dep
                          if x.get("mmsino") == key and x.get("etd") and nt(x["etd"]) >= nt(eta)], default=None)
        if next_clock:
            onward_clocks.add(next_clock.isoformat())
    return dict(official_location=town, nominal_bursts=groups,
                day_arrival_notice_rows=len(a), day_departure_notice_rows=len(b),
                day_arrival_unique_ship_and_eta=len(a_keys),
                distinct_arrival_notice_utc=arrival_clocks,
                next_same_key_departure_notice_utc=sorted(onward_clocks),
                notice_same_exact_time_and_dock_geometry=0,
                hours_between_arrival_notice_and_group_center=sorted(
                    {(nt(TIME[group])-nt(t)).total_seconds()/3600 for group in groups for t in arrival_clocks}),
                ship_positions_delivered=sum(bool(x.get("origindestinationpoint")) for x in a+b),
                detailed_event_hour_fields_only_estimates=all(
                    not any("actualarrival" in k.lower() or "actualdeparture" in k.lower() for k in x) for x in a+b),
                annual_arrivals_count=len(aru),annual_departures_count=len(dep),
                proof={k:v[1] for k,v in rows.items()})


def aerial():
    region = box(*REGION)
    req = {"geometry":{"type":"Polygon","coordinates":[list(region.exterior.coords)]}, "inputWkid":4326,
           "outputWkid":4326,"returnMetadata":True,"returnGeometry":False,"inCacheOnly":False,
           "stopOnCover":False,"filters":{"year":2024}}
    doc, proof = get(AERIAL, 62_000, payload=req)
    metadata = [(m["projectId"],m["projectName"],m["metadata"]["photoDate"]) for m in doc["projects"]]
    if not metadata or any(not t for _,_,t in metadata):
        raise ValueError("No complete campaign date returned")
    return dict(proof=proof,campaigns=metadata,
                project_metadata_dates_matching_overpass=sum(t.startswith(TARGET) for _,_,t in metadata),
                project_reference_dates_are_not_individual_photo_clocks=True)


def run(old):
    with ThreadPoolExecutor(8) as pool:
        af = pool.submit(aerial)
        bf = pool.submit(bursts)
        daily = {k:pool.submit(arrivals_departures,k) for k in ("arrivals","departures")}
        loc = {k:pool.submit(dock,k) for k in TOWNS}
        locations = {k:f.result() for k,f in loc.items()}
        year = {town:{k:pool.submit(arrivals_departures,k,d[1]) for k in daily}
                for town,d in locations.items()}
        burst, burst_proof = bf.result()
        a = af.result()
        daily_summary = {k: {"rows":len(doc),"proof":proof} for k,f in daily.items() for doc,proof in [f.result()]}
    wkb = {g:from_wkb((old/f"domain_{g}.wkb").read_bytes()) for g in BURSTS}
    proj = Transformer.from_crs(4326,3035,always_xy=True)
    output = {}
    for town,(loc, _, proof) in locations.items():
        coords = (loc["lon"],loc["lat"])
        groups = [g for g,b in burst.items() if b.covers(Point(coords))]
        p = Point(*proj.transform(*coords))
        out = schedule(town,groups,{k:f.result() for k,f in year[town].items()},coords)
        output[town] = out | {"dock_location_receipt":proof, "old_measured_scope_distance_metres":
                        {g:q.distance(p) for g,q in wkb.items()}, "old_scope_contains_dock_by_group":
                        {g:q.covers(p) for g,q in wkb.items()}}
    return dict(burst_proof=burst_proof,national_daily=daily_summary,regional_aerial=a,docks=output,
                new_located_paired_reference_ships=0,new_independently_verified_water_km2=0,
                used_aerial_imagery=False,read_raw_data=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_geometry",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=run(args.ordinary_geometry)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({t:{k:v[k] for k in ("nominal_bursts","day_arrival_notice_rows","annual_arrivals_count",
          "day_arrival_unique_ship_and_eta","next_same_key_departure_notice_utc","old_measured_scope_distance_metres")} for t,v in result["docks"].items()}))

