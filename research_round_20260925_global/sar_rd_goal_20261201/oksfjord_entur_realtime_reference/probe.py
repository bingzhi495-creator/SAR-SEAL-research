"""Bounded anonymous SIRI-ET date and ferry-line checks with one CMR footprint join."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import requests
from shapely.geometry import Point, Polygon

ENTUR = "https://api.entur.io/realtime/invalid-et/graphql"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
CONTROL = "2026-11-17"
TARGETS = {"2019-03-10": "C7E5", "2019-06-10": "2BCB",
           "2021-07-30": "D14F", "2024-03-11": "6669"}
LINES = (500, 510, 520)
DAY_QUERY = """query Codespaces($serviceDate:Date){
  allCodespaces(serviceDate:$serviceDate){ ID numberOfUpdates }
}"""
LINE_QUERY = """query K($codespaceID:String,$lineID:String,$serviceDate:Date){
  estimatedVehicleJourneyKeysForCodespaceAndLine(
    codespaceID:$codespaceID,lineID:$lineID,serviceDate:$serviceDate
  ){datedServiceJourneyID{datedServiceJourneyID serviceJourneyID}
    firstAimedDeparture numberOfUpdates}
}"""
JOURNEY_QUERY = """query J($codespaceID:String!,$lineID:String!,$datedServiceJourneyID:String!){
  estimatedVehicleJourneys(codespaceID:$codespaceID,lineID:$lineID,
    datedServiceJourneyID:$datedServiceJourneyID
  ){isValid isCancelled recordedAtTime
    recordedCalls{stopPointName quayRef actualArrivalTime actualDepartureTime
      invalidArrival invalidDeparture cancelled}}
}"""
FOCUS = {"collection_concept_id": "C2709161906-ASF",
         "temporal": "2024-03-11T15:43:12Z,2024-03-11T15:43:55Z",
         "bounding_box": "22.29,70.21,22.41,70.26", "page_size": 25}
QUAY = (22.3576, 70.2332)


def read(url, *, variables=None, operation=None, params=None):
    body = {"query": operation, "variables": variables} if operation else None
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.request("POST" if operation else "GET", url, json=body, params=params,
                             timeout=(7, 12), stream=True) as response:
            payload = response.raw.read(180_001, decode_content=True)
            if len(payload) > 180_000:
                raise ValueError("Public response exceeds the bound")
            response.raise_for_status()
            value = json.loads(payload)
            if value.get("errors"):
                raise ValueError("GraphQL did not return a valid public data response")
            return value, {"url": response.url, "status": response.status_code,
                           "bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def date_sample(day):
    value, meta = read(ENTUR, operation=DAY_QUERY, variables={"serviceDate": day})
    rows = value["data"]["allCodespaces"]
    return meta | {"service_date": day, "raw_suffix": TARGETS.get(day),
                   "operator_count": len(rows),
                   "fin_updates": next((x["numberOfUpdates"] for x in rows
                                        if x["ID"] == "FIN"), None)}


def actual_at_quay(line):
    line_params = {"codespaceID":"FIN", "lineID":f"FIN:Line:2{line}"}
    value, meta = read(ENTUR, operation=LINE_QUERY,
                       variables=line_params | {"serviceDate": CONTROL})
    keys = value["data"]["estimatedVehicleJourneyKeysForCodespaceAndLine"]
    ordered = sorted(keys, key=lambda row: row["firstAimedDeparture"] or "")
    token = ordered[0]["datedServiceJourneyID"]
    jid = token["datedServiceJourneyID"] or f"{CONTROL}:{token['serviceJourneyID']}"
    value, run_meta = read(ENTUR, operation=JOURNEY_QUERY,
                           variables=line_params | {"datedServiceJourneyID": jid})
    updates = value["data"]["estimatedVehicleJourneys"]
    calls = [record for u in updates if u["isValid"] and not u["isCancelled"]
             for record in u.get("recordedCalls") or []
             if "ksfjord" in str(record["stopPointName"]).lower() and not record["cancelled"]]
    # Multiple chronological messages can carry the same original event.
    actual = set()
    for record in calls:
        for what, field, flag in (("arrival", "actualArrivalTime", "invalidArrival"),
                                 ("departure", "actualDepartureTime", "invalidDeparture")):
            if record[field] and not record[flag]:
                actual.add((what, record[field], bool(record["quayRef"])))
    times = [datetime.fromisoformat(t.replace("Z", "+00:00")) for _, t, _ in actual]
    run_meta.update(updates=len(updates), valid_quay_update_calls=len(calls),
                    actual_arrivals=sum(k == "arrival" for k, _, _ in actual),
                    actual_departures=sum(k == "departure" for k, _, _ in actual),
                    actual_with_quay=sum(q for _, _, q in actual),
                    nonzero_seconds=sum(bool(t.second or t.microsecond) for t in times),
                    timezone_aware=sum(t.tzinfo is not None for t in times))
    return {"line": line, "journey_keys": len(keys), "index_response": meta,
            "earliest_service_journey_response": run_meta}


def footprint():
    value, meta = read(CMR, params=FOCUS)
    assert len(value["items"]) < FOCUS["page_size"]
    checked = []
    for item in value["items"]:
        info = item["umm"]
        geom = info["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        covered = any(Polygon([(x["Longitude"],x["Latitude"])
                               for x in ring["Boundary"]["Points"]]).covers(Point(QUAY))
                      for ring in geom)
        checked.append({"concept_id": item["meta"]["concept-id"], "name": info["GranuleUR"],
                        **info["TemporalExtent"]["RangeDateTime"], "quay_proxy_covered": covered})
    return meta | {"records": checked, "public_terminal_proxy_lon_lat": QUAY}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=7) as pool:
        dates = {d: pool.submit(date_sample, d) for d in (
            *TARGETS, "2024-12-01", "2025-12-01", CONTROL)}
        control = {n: pool.submit(actual_at_quay, n) for n in LINES}
        f = pool.submit(footprint)
        output = {"date_samples": [p.result() for p in dates.values()],
                  "actual_control": [p.result() for p in control.values()],
                  "cmr_quay_coverage": f.result(), "new_independent_events_in_raw_window": 0,
                  "new_independently_scoreable_km2": 0}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
