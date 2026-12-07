"""Bounded official Level-0, focused-burst and actual ferry-call audit."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shapely.geometry import Point, Polygon, shape

CAT = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DL = "https://download.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
ENTUR = "https://api.entur.io/realtime/invalid-et/graphql"
EODC = "https://catalogue.services.eodc.eu/collections/S1_RAW/items/"
POINTS = {"Oksfjord": (22.3576, 70.2332), "Hasvik": (22.16169, 70.48374),
          "Tverrfjord": (22.26855, 70.23027)}
BOX = "22.10,70.20,22.41,70.52"
LINES = (500, 510, 520)
DAYS = ("2026-12-03", "2026-12-04")
WINDOWS = {"13A0": ("2026-12-03T05:11:23Z", "2026-12-03T05:12:00Z"),
           "72ED+B39F": ("2026-12-03T15:42:07Z", "2026-12-03T15:43:08Z"),
           "C812": ("2026-12-04T05:02:55Z", "2026-12-04T05:03:32Z")}
DAY_QUERY = """query Day($serviceDate:Date){
  allCodespaces(serviceDate:$serviceDate){ID numberOfUpdates}
}"""
LINE_QUERY = """query Line($codespaceID:String,$lineID:String,$serviceDate:Date){
  estimatedVehicleJourneyKeysForCodespaceAndLine(
    codespaceID:$codespaceID,lineID:$lineID,serviceDate:$serviceDate
  ){datedServiceJourneyID{datedServiceJourneyID serviceJourneyID}
    firstAimedDeparture numberOfUpdates}
}"""
CALL_QUERY = """query Calls($codespaceID:String!,$lineID:String!,$datedServiceJourneyID:String!){
  estimatedVehicleJourneys(codespaceID:$codespaceID,lineID:$lineID,
    datedServiceJourneyID:$datedServiceJourneyID
  ){isValid isCancelled recordedAtTime
    recordedCalls{stopPointName quayRef actualArrivalTime actualDepartureTime
      invalidArrival invalidDeparture cancelled}}
}"""
FALLBACK_CAP = 384 * 1024


def dt(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def fetch(url, *, params=None, query=None, variables=None, prefix=False):
    headers = {"Accept-Encoding": "identity"}
    cap = 256 if prefix else FALLBACK_CAP
    if prefix:
        headers["Range"] = "bytes=0-255"
    body = {"query": query, "variables": variables} if query else None
    for attempt in range(2):
        try:
            with requests.Session() as session:
                session.auth = lambda request: request
                with session.request("POST" if query else "GET", url, json=body, params=params,
                                     headers=headers, timeout=(6, 12), stream=True,
                                     allow_redirects=False) as response:
                    payload = response.raw.read(cap if prefix else cap + 1, decode_content=True)
                    status = response.status_code
                    meta = {"url": response.url, "status": status, "body_bytes": len(payload),
                            "sha256": sha256(payload).hexdigest(),
                            "content_type": response.headers.get("Content-Type"),
                            "content_range": response.headers.get("Content-Range")}
                    location = response.headers.get("Location")
                    if location:
                        parsed = urlsplit(location)
                        meta["redirect_host"] = parsed.hostname
                        meta["redirect_path"] = parsed.path
                    if prefix:
                        meta["requested_range"] = headers["Range"]
                    if prefix or status != 200:
                        return meta, None, location
                    if len(payload) > cap:
                        raise ValueError("Response exceeds byte cap")
                    parsed = json.loads(payload)
                    if parsed.get("errors"):
                        raise ValueError("Unsuccessful GraphQL operation")
                    return meta, parsed, location
        except requests.RequestException:
            if attempt == 1:
                raise
    raise AssertionError("No response")


def radar_catalog():
    west, south, east, north = BOX.split(",")
    ring = f"{west} {south},{east} {south},{east} {north},{west} {north},{west} {south}"
    p = {"$filter": "Collection/Name eq 'SENTINEL-1' and "
         "(startswith(Name,'S1C_IW_RAW') or startswith(Name,'S1D_IW_RAW')) and "
         "ContentDate/Start ge 2026-12-03T00:00:00.000Z and "
         "ContentDate/Start lt 2026-12-08T00:00:00.000Z and "
         f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({ring}))')",
         "$select": "Id,Name,ContentDate,GeoFootprint,Online,ContentLength", "$top": 60}
    meta, value, _ = fetch(CAT, params=p)
    assert value is not None and not value.get("@odata.nextLink")
    rows = {}
    for row in value["value"]:
        key = row["Name"].removesuffix(".SAFE").split("_")[-1]
        geo = shape(row.pop("GeoFootprint"))
        rows[key] = row | {"terminal_proxies_inside": [k for k, p in POINTS.items()
                                                        if geo.covers(Point(p))]}
    return meta, dict(sorted(rows.items()))


def burst_catalog(task):
    label, (start, end) = task
    meta, doc, _ = fetch(CMR, params={"collection_concept_id": "C2709161906-ASF",
                                     "bounding_box": BOX, "temporal": start + "," + end,
                                     "page_size": 25})
    assert doc is not None and len(doc["items"]) < 25
    rows = []
    for rec in doc["items"]:
        umm = rec["umm"]
        rings = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        polys = [Polygon([(p["Longitude"], p["Latitude"]) for p in ring["Boundary"]["Points"]])
                 for ring in rings]
        points = [k for k, point in POINTS.items() if any(p.covers(Point(point)) for p in polys)]
        if points:
            rows.append({"granule": umm["GranuleUR"], "concept": rec["meta"]["concept-id"],
                         **umm["TemporalExtent"]["RangeDateTime"], "terminal_proxies": points})
    return label, meta | {"total_query_records": len(doc["items"]), "matches": rows}


def asset_reads(task):
    key, product = task
    name = product["Name"]
    node_url = f"{DL}({product['Id']})/Nodes({name})/Nodes"
    nodes_meta, nodes, _ = fetch(node_url)
    assert nodes is not None
    pols = ("vv", "vh")
    signals = {pol: next(n for n in nodes["result"] if f"-raw-s-{pol}-" in n["Name"]
                         and n["Name"].endswith("-" + name.split("_")[-2].lower() + ".dat"))
               for pol in pols}
    cmeta, c, _ = fetch(CMR, params={"provider": "ASF", "granule_ur": name[:-5] + "-RAW"})
    assert c is not None and len(c["items"]) == 1
    citem = c["items"][0]
    cmeta["concept"] = citem["meta"]["concept-id"]
    redirects = {}
    if key == "13A0":
        target = next(u["URL"] for u in citem["umm"]["RelatedUrls"] if u["Type"] == "GET DATA")
        redirects["asf_search_asset"], _, loc = fetch(target, prefix=True)
        if loc and urlsplit(loc).hostname == "sentinel1.asf.alaska.edu":
            redirects["asf_file_server"], _, _ = fetch(loc, prefix=True)
        eodc_meta, e, _ = fetch(EODC + name)
        redirects["eodc_catalogue"] = eodc_meta
        if e:
            redirects["eodc_vv"], _, _ = fetch(e["assets"]["VV"]["href"], prefix=True)
    return key, {"cdse_nodes": nodes_meta, "cmr_raw": cmeta,
                 "direct_prefixes": {
                     p: {"declared_bytes": n["ContentLength"], "name": n["Name"],
                         **fetch(n["Nodes"]["uri"].removesuffix("/Nodes") + "/$value",
                                 prefix=True)[0]}
                     for p, n in signals.items()}, "alternate_routes": redirects}


def date_audit(day):
    meta, value, _ = fetch(ENTUR, query=DAY_QUERY, variables={"serviceDate": day})
    rows = value["data"]["allCodespaces"]
    fin = next((r["numberOfUpdates"] for r in rows if r["ID"] == "FIN"), None)
    return day, meta | {"operator_count": len(rows), "fin_update_count": fin}


def jouney_indices(task):
    line, day = task
    vars_ = {"codespaceID": "FIN", "lineID": f"FIN:Line:2{line}"}
    meta, j, _ = fetch(ENTUR, query=LINE_QUERY, variables=vars_ | {"serviceDate": day})
    keys = j["data"]["estimatedVehicleJourneyKeysForCodespaceAndLine"]
    assert all(r["firstAimedDeparture"] for r in keys)
    return (line, day), (keys, vars_, meta)


def actual_calls(task):
    line, day, vars_, k = task
    token = k["datedServiceJourneyID"]
    jid = token["datedServiceJourneyID"] or f"{day}:{token['serviceJourneyID']}"
    meta, j, _ = fetch(ENTUR, query=CALL_QUERY, variables=vars_ | {"datedServiceJourneyID": jid})
    updates = j["data"]["estimatedVehicleJourneys"]
    actual = set()
    for u in updates:
        if not u["isValid"] or u["isCancelled"]:
            continue
        for call in u.get("recordedCalls") or []:
            if call["cancelled"] or not call["quayRef"]:
                continue
            name = str(call["stopPointName"]).casefold()
            normalized = {"hasvik ferjekai": "Hasvik", "øksfjord ferjekai": "Oksfjord",
                          "tverrfjord ferjekai": "Tverrfjord"}.get(name)
            for label, field, flag in (("arrival", "actualArrivalTime", "invalidArrival"),
                                       ("departure", "actualDepartureTime", "invalidDeparture")):
                if call[field] and not call[flag]:
                    value = dt(call[field])
                    assert value.tzinfo is not None
                    actual.add((normalized, name, call["quayRef"], label, value))
    return {"line": line, "day": day, "meta": meta, "updates": len(updates),
            "actual": actual, "aimed": dt(k["firstAimedDeparture"])}


def independent_comparison(bursts, rows):
    results = {}
    for label, catalog in bursts.items():
        matches = catalog["matches"]
        bounds = {p: sorted({(dt(m["BeginningDateTime"]), dt(m["EndingDateTime"]))
                             for m in matches if p in m["terminal_proxies"]}) for p in POINTS}
        scope = {}
        for terminal, intervals in bounds.items():
            subsets = []
            for start, end in intervals:
                signed_events = []
                brackets = []
                day = start.date().isoformat()
                for row in rows:
                    if row["day"] != day:
                        continue
                    selected = defaultdict(lambda: defaultdict(set))
                    for point, _, quay, kind, time in row["actual"]:
                        if point != terminal:
                            continue
                        selected[quay][kind].add(time)
                        delta = ((time - start).total_seconds() if time < start else
                                 (time - end).total_seconds() if time > end else 0.0)
                        signed_events.append((delta, row["line"], kind))
                    for by_kind in selected.values():
                        arrival, departure = by_kind["arrival"], by_kind["departure"]
                        if len(arrival) == len(departure) == 1 and next(iter(arrival)) <= start \
                            and end <= next(iter(departure)):
                            brackets.append(round((next(iter(departure)) - next(iter(arrival)))
                                                  .total_seconds(), 3))
                nearest = min(signed_events, key=lambda event: abs(event[0]), default=None)
                subsets.append({"start": start.isoformat(), "end": end.isoformat(),
                                "tested_event_count": len(signed_events),
                                "nearest_signed_boundary_delta_s": round(nearest[0], 6)
                                if nearest else None, "nearest_line": nearest[1] if nearest else None,
                                "nearest_event_type": nearest[2] if nearest else None,
                                "inside_event_count": sum(item[0] == 0 for item in signed_events),
                                "unique_same_journey_quay_bracket_lengths_s": sorted(brackets)})
            scope[terminal] = subsets
        results[label] = scope
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=8) as pool:
        cat = pool.submit(radar_catalog)
        bursts = pool.map(burst_catalog, WINDOWS.items())
        dates = pool.map(date_audit, DAYS)
        indices = pool.map(jouney_indices, [(line, day) for line in LINES for day in DAYS])
        cdse, products = cat.result()
        assert set(products) == {p for label in WINDOWS for p in label.split("+")}
        future_assets = pool.map(asset_reads, products.items())
        bursts = dict(bursts)
        dates = dict(dates)
        index_read = {}
        choices = []
        for (line, day), (keys, vars_, meta) in indices:
            selection = [k for k in keys if any(abs((dt(k["firstAimedDeparture"]) - dt(start))
                         .total_seconds()) <= 90 * 60 for start, _ in WINDOWS.values()
                         if start.startswith(day))]
            choices.extend((line, day, vars_, k) for k in selection)
            index_read[f"{line}_{day}"] = meta | {"total_journeys": len(keys),
                                                 "journeys_locally_checked": len(selection)}
        calls = list(pool.map(actual_calls, choices))
        assets = dict(future_assets)
    coverage = {}
    for label, group in bursts.items():
        for m in group["matches"]:
            m["contained_product_parents"] = [p for p in label.split("+") if
                    dt(products[p]["ContentDate"]["Start"]) <= dt(m["BeginningDateTime"]) and
                    dt(m["EndingDateTime"]) <= dt(products[p]["ContentDate"]["End"])]
            assert m["contained_product_parents"]
    compare = independent_comparison(bursts, calls)
    for day in DAYS:
        rows = [r for r in calls if r["day"] == day]
        coverage[day] = {"journeys": len(rows), "update_rows": sum(r["updates"] for r in rows),
                         "actual_with_quay_rows_deduped_per_journey": sum(len(r["actual"]) for r in rows),
                         "body_bytes": sum(r["meta"]["body_bytes"] for r in rows),
                         "registered_terminal_name_kinds": sorted({p for r in rows
                             for p, _, _, _, _ in r["actual"] if p is not None})}
    status = [r for a in assets.values() for r in
              (*a["direct_prefixes"].values(), *a["alternate_routes"].values())
              if "requested_range" in r]
    science = sum(r["body_bytes"] for r in status if r["status"] in (206, 200)
                  and not (r["content_type"] or "").startswith(("text/", "application/json")))
    result = {"public_terminal_proxies_lon_lat": POINTS, "radar_catalogue": cdse,
              "products": products, "actual_footprint_bursts": bursts, "assets": assets,
              "entur_date_audits": dates, "entur_route_indices": index_read,
              "entur_ferry_events_aggregate": coverage, "registered_terminal_time_comparison": compare,
              "anonymous_source_science_bytes": science, "independently_scoreable_area_km2": 0}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
