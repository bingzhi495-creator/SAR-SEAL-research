#!/usr/bin/env python3
"""Bounded anonymous lock/reference and measured Capella admission audit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

import requests
from pyproj import Transformer
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform

ARCGIS = ("https://services7.arcgis.com/n1YM8pTrFmm7L4hs/ArcGIS/rest/services/"
          "Locks/FeatureServer/0/query")
USACE = "https://ndc.ops.usace.army.mil/ords/lpms/"
CAPELLA = "https://capella-open-data.s3.us-west-2.amazonaws.com/"
CAPELLA_DATES = "stac/capella-open-data-by-datetime/capella-open-data-2026/"
NEW_ORLEANS = ("https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/"
               "7eed79b0-ce73-4044-8a57-c775567e4168/2025-02-09-03-59-17_UMBRA-08/"
               "2025-02-09-03-59-17_UMBRA-08.stac.v2.json")
GOTHENBURG_ID = "CAPELLA_C18_SP_CPHD_HH_20261121061139_20261121061239"
OFFICIAL_PORT = "https://www.portofgothenburg.com"


def anonymous_read(url, *, params=None, limit=200_000, byte_range=None):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        offset, length = byte_range
        end = offset + length - 1
        headers["Range"] = f"bytes={offset}-{end}"
        limit = length
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params=params, headers=headers, stream=True,
                         timeout=(12, 22)) as response:
            if byte_range:
                expected = f"bytes {offset}-{end}/"
                if (response.status_code != 206 or
                        not response.headers.get("Content-Range", "").startswith(expected)):
                    raise ValueError("Server did not return the exact requested bytes")
            else:
                response.raise_for_status()
            body = response.raw.read(limit + 1, decode_content=True)
            if len(body) > limit or (byte_range and len(body) != limit):
                raise ValueError("Reply breached the declared byte limits")
            receipt = {"url": response.url, "status": response.status_code,
                       "bytes": len(body), "sha256": sha256(body).hexdigest(),
                       "http_date": response.headers.get("Date")}
            if byte_range:
                receipt["content_range"] = response.headers["Content-Range"]
            return body, receipt


def locks_inventory():
    fields = "REGION,RIVERCD,LOCKCD,CHMBCD,LENGTH,WIDTH,STATUS"
    body, source = anonymous_read(ARCGIS, params={"where": "1=1", "outFields": fields,
                                                      "outSR": 4326, "f": "geojson"})
    count_body, count_source = anonymous_read(
        ARCGIS, params={"where": "1=1", "returnCountOnly": "true", "f": "json"})
    features = json.loads(body)["features"]
    if len(features) != json.loads(count_body)["count"]:
        raise ValueError("Incomplete government lock layer")
    locks = [(shape(row["geometry"]), row["properties"]) for row in features
             if row["geometry"]]
    return locks, {"point_count": len(locks), "features": source, "count": count_source}


def sentinel_screen(catalog_cache, locks):
    if catalog_cache is None:
        return None
    cases = {}
    for page in sorted(catalog_cache.glob("cmr[0-9]*.json")):
        cases.update(json.loads(page.read_text(encoding="utf-8")))
    chile = json.loads((catalog_cache / "cdse_20250331T094256.json").read_text(
        encoding="utf-8"))["value"][0]
    cases[chile["Name"]] = {"points": chile["GeoFootprint"]["coordinates"]}
    if len(cases) != 145:
        raise ValueError("The input must contain the known public 145-product catalogue")
    screened = 0
    matches = 0
    near = 0
    skipped_wrap = 0
    for data in cases.values():
        footprint = Polygon(data["points"][0])
        if footprint.bounds[2] - footprint.bounds[0] >= 180:
            skipped_wrap += 1
            continue
        screened += 1
        matches += any(footprint.covers(point) for point, _ in locks)
        near += any(footprint.distance(point) <= .02 for point, _ in locks)
    return {"inventory_products": len(cases), "screened": screened,
            "skipped_longitude_wrap": skipped_wrap, "products_with_covered_centers": matches,
            "products_with_center_in_0_02_degree_guard": near}


def capella_inventory(locks):
    namespace = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    body, listing = anonymous_read(CAPELLA, params={
        "list-type": 2, "max-keys": 1000, "prefix": CAPELLA_DATES + "capella-open-data-2026-11/"})
    root = ET.fromstring(body)
    keys = [element.text for element in root.findall("s:Contents/s:Key", namespace)]
    if root.findtext("s:IsTruncated", namespaces=namespace) != "false":
        raise ValueError("November inventory became larger than one complete page")
    cphd_keys = [key for key in keys if "_CPHD_" in key and not key.endswith("/catalog.json")]
    items = []
    city = None
    for key in cphd_keys:
        item_body, item_source = anonymous_read(CAPELLA + key, limit=20_000)
        item = json.loads(item_body)
        footprint = shape(item["geometry"])
        has_native = any(asset.get("type") == "application/vnd.cphd"
                         for asset in item["assets"].values())
        items.append({"id": item["id"], "source": item_source, "cphd_asset_listed": has_native,
                      "covered_lock_centers": sum(footprint.covers(p) for p, _ in locks),
                      "centers_in_0_025_degree_guard": sum(footprint.distance(p) <= .025
                                                           for p, _ in locks)})
        if item["id"] == GOTHENBURG_ID:
            city = item
    if city is None:
        raise ValueError("Known Gothenburg item missing from the authoritative index")
    return city, {"inventory_response": listing, "item_count_including_catalog_nodes": len(keys),
                  "cphd_item_count": len(cphd_keys), "items": items}


def new_orleans(locks):
    raw, source = anonymous_read(NEW_ORLEANS, limit=20_000)
    project = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True).transform
    footprint = transform(project, shape(json.loads(raw)["geometry"]))
    nearby = []
    for center, prop in locks:
        if prop["REGION"] != "GU" or prop["RIVERCD"] != "GI":
            continue
        meters = footprint.distance(transform(project, center))
        if meters < 15_000:
            half_diagonal = .3048 * (prop["LENGTH"] ** 2 + prop["WIDTH"] ** 2) ** 0.5 / 2
            nearby.append({"public_lock_number": prop["LOCKCD"],
                           "center_distance_to_nominal_footprint_m": round(meters, 3),
                           "chamber_half_diagonal_from_reported_dimensions_m":
                               round(half_diagonal, 3)})
    nearby.sort(key=lambda item: item["center_distance_to_nominal_footprint_m"])
    return {"scene": source, "nominal_area_km2": round(footprint.area / 1e6, 6),
            "nearby_public_lock_chambers": nearby}


def lockage_window():
    api, api_source = anonymous_read(USACE + "open-api-catalog/json/", limit=12_000)
    names = [p["name"] for p in json.loads(api)["paths"]["/traffic_report"]["get"]["parameters"]]
    body, source = anonymous_read(USACE + "json/traffic_report",
                                   params={"in_lock": "05", "in_river": "GI"})
    locks = json.loads(body)
    f = "%m/%d/%y %H:%M"
    times = {key: [datetime.strptime(event[key].strip(), f)
                   for event in locks if event.get(key) and event[key].strip()]
             for key in ("arrivalDate", "solDate", "endOfLockage")}
    excerpts = {key: {"count": len(arr), "minimum_local": min(arr).isoformat() if arr else None,
                      "maximum_local": max(arr).isoformat() if arr else None}
                for key, arr in times.items()}
    return {"openapi": api_source, "documented_query_fields": names,
            "realtime_harvey_positive_control": source, "records": len(locks),
            "reported_timezones": sorted({event["timezone"] for event in locks}),
            "local_event_field_ranges": excerpts,
            "historical_case_is_in_returned_event_range": any(
                value.date().isoformat() == "2025-02-08"
                for values in times.values() for value in values)}


def capella_signal(city):
    url = city["assets"]["HH"]["href"]
    header, head_source = anonymous_read(url, byte_range=(0, 8192))
    head = header.split(b"\x0c", 1)[0].decode("ascii")
    if not head.startswith("CPHD/1.1.0"):
        raise ValueError("Expected Capella CPHD 1.1.0")
    offsets = {key: int(value) for key, value in re.findall(r"^([A-Z_]+) := (\d+)$", head, re.M)}
    raw, xml_source = anonymous_read(url, byte_range=(offsets["XML_BLOCK_BYTE_OFFSET"],
                                                      offsets["XML_BLOCK_SIZE"]))
    node = ET.fromstring(raw)
    data = node.find("{*}Data")
    channel = data.find("{*}Channel")
    n_vectors = int(channel.findtext("{*}NumVectors"))
    n_samples = int(channel.findtext("{*}NumSamples"))
    pvp_size = int(data.findtext("{*}NumBytesPVP"))
    if data.findtext("{*}SignalArrayFormat") != "CI4":
        raise ValueError("Only the declared CI4 asset is included in this audit")
    pvp = node.find("{*}PVP")
    fields = {"TxTime": ">d", "RcvTime": ">d", "SIGNAL": ">q"}
    indices = (0, n_vectors // 2, n_vectors - 1)
    pp_bytes = offsets["PVP_BLOCK_BYTE_OFFSET"] + int(channel.findtext("{*}PVPArrayByteOffset"))
    timeline = node.find("{*}Global/{*}Timeline")
    epoch = datetime.fromisoformat(timeline.findtext("{*}CollectionStart").replace("Z", "+00:00"))
    observed = []
    for index in indices:
        vector, source = anonymous_read(url, byte_range=(pp_bytes + index * pvp_size, pvp_size))
        values = {name: struct.unpack_from(fmt, vector, 8 * int(
            pvp.find("{*}" + name).findtext("{*}Offset")))[0] for name, fmt in fields.items()}
        observed.append({"vector": index, **values, "source": source})
    signal_index = (indices[1] * n_samples + n_samples // 2 - 64) * 4
    signal_start = offsets["SIGNAL_BLOCK_BYTE_OFFSET"] + int(channel.findtext(
        "{*}SignalArrayByteOffset"))
    pairs, sample_source = anonymous_read(url, byte_range=(signal_start + signal_index, 512))
    samples = list(struct.iter_unpack(">hh", pairs))
    properties = city["properties"]
    utc_stac = {field: properties[field] for field in ("start_datetime", "datetime", "end_datetime")}
    pulses = [(epoch + timedelta(seconds=row["TxTime"])).isoformat() for row in observed]
    t0 = datetime.fromisoformat(utc_stac["start_datetime"].replace("Z", "+00:00"))
    return {"ranged_header": head_source, "ranged_xml": xml_source, "ranged_signal": sample_source,
            "stac_timing": utc_stac, "xml_collection_start": epoch.isoformat(),
            "xml_plus_pvp_tx_first_center_last": pulses,
            "native_start_minus_stac_start_seconds": (epoch - t0).total_seconds(),
            "pvp_read": observed, "decoded_complex_pairs": len(samples),
            "nonzero_complex_pairs": sum(bool(i or q) for i, q in samples),
            "signal_domain": node.findtext("{*}Global/{*}DomainType")}


def parse_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def gothenburg_port_reference(city, signal):
    query = {"sortOrder": "ASC", "from": "2026-11-20T00:00:00.000Z",
             "to": "2026-11-22T23:59:59.999Z", "count": 100}
    begin, end = parse_utc(query["from"]), parse_utc(query["to"])
    stac = signal["stac_timing"]
    native = signal["xml_plus_pvp_tx_first_center_last"]
    union_start = min(parse_utc(stac["start_datetime"]), parse_utc(native[0]))
    union_end = max(parse_utc(stac["end_datetime"]), parse_utc(native[-1]))
    guard = timedelta(minutes=1)
    receipt = {}
    by_event = {}
    for event in ("arrival", "departure"):
        event_url = OFFICIAL_PORT + "/api-aad/web-backend/v1/" + event
        content, source = anonymous_read(event_url, params=query)
        page = json.loads(content)
        if int(page["count"]) != len(page["items"]) or int(page["count"]) >= query["count"]:
            raise ValueError("Incomplete fetched port event page")
        field = event + "Time"
        actual = [row for row in page["items"] if row.get("isActual") is True
                  and begin <= parse_utc(row[field]) <= end]
        grouped = {}
        for row in actual:
            if row.get("portcallId"):
                grouped.setdefault(row["portcallId"], []).append(row)
        by_event[event] = grouped
        receipt[event] = {"response": source, "rows": len(page["items"]),
                          "rows_actual_before_date_filter": sum(
                              row.get("isActual") is True for row in page["items"]),
                          "rows_actual_in_padded_query_window": len(actual),
                          "actual_events_in_radar_union": sum(
                              union_start <= parse_utc(row[field]) <= union_end for row in actual)}
    matched = []
    for key in by_event["arrival"].keys() & by_event["departure"].keys():
        arrivals = by_event["arrival"][key]
        departures = by_event["departure"][key]
        if len(arrivals) != 1 or len(departures) != 1:
            continue
        a, d = arrivals[0], departures[0]
        if a.get("quay") and a["quay"] == d.get("quay") and (
                parse_utc(a["arrivalTime"]) < union_start - guard and
                parse_utc(d["departureTime"]) > union_end + guard):
            matched.append(a)
    ferry_count = sum(row["quay"] == "27" and row.get("harbourPart") == "FERRY"
                      for row in matched)

    operator = ("https://www.stenaline.se/rutter/goteborg-fredrikshamn/hamnen-i-goteborg")
    body, source = anonymous_read(operator, limit=1_400_000)
    text = re.sub(r"<[^>]*>", " ", body.decode("utf-8", errors="replace"))
    match = re.search(r"GPS:\s*(57\.\d+)\s*,\s*(11\.\d+)", text)
    if not match:
        raise ValueError("Ferry operator GPS tag no longer matches its public HTML")
    lat, lon = map(float, match.groups())
    project = Transformer.from_crs(4326, 32632, always_xy=True).transform
    city_geom = transform(project, shape(city["geometry"]))
    terminal = transform(project, Point(lon, lat))
    notices = (
        ("Ufs 2018:723/13467, n-q",
         "https://ufs.sjofartsverket.se/pdf/2018/723EN.pdf#page=9",
         [(56.601, 42.132), (56.605, 42.124), (56.721, 42.136), (56.717, 42.145)]),
        ("Ufs 2026:1141/20456, g-k",
         "https://ufs.sjofartsverket.se/en/Current/NoticeDetails?from=products&notice=20456",
         [(56.970, 42.150), (56.966, 42.148), (56.950, 42.170),
          (57.014, 42.194), (57.012, 42.187)]),
    )
    charted_water = []
    for notice, href, minutes in notices:
        polygon = transform(project, Polygon([(11 + x / 60, 57 + y / 60) for x, y in minutes]))
        charted_water.append({"notice": notice, "source": href, "vertices": len(minutes),
                              "charted_polygon_area_m2": round(polygon.area, 3),
                              "inside_nominal_footprint": city_geom.covers(polygon),
                              "minimum_distance_to_nominal_boundary_m":
                                  round(city_geom.boundary.distance(polygon), 3),
                              "fully_inside_with_200m_buffer": city_geom.covers(polygon.buffer(200))})

    return {"charted_water": charted_water, "official_event_aggregate": receipt,
            "padded_span_utc": [query["from"], query["to"]],
            "port_time_guard_seconds": int(guard.total_seconds()),
            "radar_metadata_union": [union_start.isoformat(), union_end.isoformat()],
            "unambiguous_same_quay_call_intervals_bracketing_union": len(matched),
            "civil_denmark_ferry_berth_call_intervals_bracketing_union": ferry_count,
            "operator_fixed_terminal_source": source,
            "terminal_fixed_marker_inside_cphd_nominal_footprint": city_geom.covers(terminal),
            "marker_interior_margin_m": round(city_geom.boundary.distance(terminal), 3),
            "terminal_1000m_guard_fully_inside": city_geom.covers(terminal.buffer(1000)),
            "nominal_cphd_footprint_area_km2": round(city_geom.area / 1e6, 6),
            "official_berth_sources": [
                OFFICIAL_PORT + "/maritime/berth-specifications/",
                ("https://bransch.trafikverket.se/contentassets/"
                 "971f8b2d479e4f4a82c054e6bfa4a3fc/sjofart/goteborg.pdf#page=16"),
                ("https://msi.nga.mil/api/publications/download?"
                 "key=16694491%2FSFH00000%2FPub193bk.pdf&type=view#page=113")],
            "availability": "single confirmed call as a berth-level control, no point or whole-water truth"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-cache", type=Path,
                        help="Ordinary CMR/CDSE 145-parent metadata only")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        lock_future = pool.submit(locks_inventory)
        events = pool.submit(lockage_window)
        locks, geography = lock_future.result()
        city, commercial = capella_inventory(locks)
        native = pool.submit(capella_signal, city)
        receipt = {"generation_started_utc": datetime.now(timezone.utc).isoformat(),
                   "usace_inventory": geography,
                   "sentinel145": sentinel_screen(args.catalog_cache, locks),
                   "umbra_new_orleans": new_orleans(locks),
                   "capella_november": commercial, "usace_lifecycle": events.result(),
                   "capella_gothenburg": native.result()}
    receipt["gothenburg_port_reference"] = gothenburg_port_reference(city, receipt["capella_gothenburg"])
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()



