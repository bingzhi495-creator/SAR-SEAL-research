"""Bounded anonymous verification of Gdańsk weather and Klaipėda port calls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from bs4 import BeautifulSoup
import requests
from shapely.geometry import Point, Polygon, shape


CALLS = "https://api.dataportal.gov.lt/v1/data/organizations/240329870/tables/laivas/query"
CMR = "https://cmr.earthdata.nasa.gov/search/"
IMGW = ("https://danepubliczne.imgw.pl/data/dane_pomiarowo_obserwacyjne/"
        "dane_meteorologiczne/terminowe/synop/")
GATE = "https://www.klaipedatraffic.lt/"
BERTHS = GATE + "overlays/berth_numbers.geojson"
CLOCK = "faktinis_atvykimas_isvykimas"
SHIP = "laivo_registracijos_numeris"
DIRECTION = "laivo_plaukimo_kryptis"
BERTH = "stovejimo_vieta"
BERTH_TYPE = "stovejimo_vietos_tipas"
DAY = "2025-07-24"
CENTRE = "2025-07-24T05:00:10.168Z"
TIME_SHIFTS = {"api_utc": timedelta(0), "possible_vilnius_wall_clock": timedelta(hours=3)}
SCENES = {
    "5996_raw": "G3621632688-ASF",
    "f02a_264936_vv": "G3621643701-ASF",
    "f02a_264936_vh": "G3621647649-ASF",
    "f02a_264937_vv": "G3621647611-ASF",
    "f02a_264937_vh": "G3621643349-ASF",
}


def utc(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def read(url, cap, *, query=None, body=None, expected=200):
    method = "GET" if body is None else "POST"
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.request(method, url, params=query, json=body, timeout=(10, 20),
                             stream=True, allow_redirects=False,
                             headers={"Accept-Encoding": "identity"}) as response:
            payload = response.raw.read(cap + 1, decode_content=True)
            if len(payload) > cap or response.status_code != expected:
                raise RuntimeError(f"{url}: HTTP {response.status_code}, {len(payload)} bytes")
            return payload, {"url": response.url, "method": method, "http": response.status_code,
                             "bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def weather_and_poland():
    package, receipt = read(IMGW + "2023/2023_155_s.zip", 524288)
    headings, header_receipt = read(IMGW + "s_t_nag%C5%82%C3%B3wek.csv", 4096)
    fields = next(csv.reader(StringIO(headings.decode("ascii"))))
    with ZipFile(BytesIO(package)) as archive:
        member, = archive.infolist()
        if member.file_size > 4000000:
            raise RuntimeError("Oversized station archive member")
        rows = csv.DictReader(StringIO(archive.read(member).decode("cp1250")), fieldnames=fields)
        selected = [row for row in rows if (row["ROK"], row["MC"], row["DZ"], row["GG"]) in
                    {("2023", "06", "15", "16"), ("2023", "06", "15", "17")}]
    if len(selected) != 2 or {row["NSP"] for row in selected} != {"354180155"}:
        raise RuntimeError("Missing fixed IMGW station hours")
    cols = {"wind_from_deg": "KRWR", "wind_mps": "FWR", "air_temperature_c": "TEMP",
            "sea_level_pressure_hpa": "PPPM", "automatic_visibility_m": "WIDA"}
    observations = []
    for row in selected:
        observations.append({"utc": f"2023-06-15T{row['GG']}:00:00Z",
                             **{name: float(row[key]) for name, key in cols.items()}})
    listing, listed = read("https://api.dane.gov.pl/1.4/datasets/1468/resources",
                           65536, query={"page": 1, "per_page": 50})
    listing = json.loads(listing)
    ports = {entry["id"]: entry["attributes"]["title"] for entry in listing["data"]
             if entry["id"] in {"24935", "24938", "24941", "24942"}}
    if len(ports) != 4 or not all("06.2020" in name for name in ports.values()):
        raise RuntimeError("Unexpected Polish vessel-record catalogue")
    webcam_url = "https://www.gdansk.pl/tv/Kamera-online-widok-na-plaze-w-Brzeznie,v,4134"
    webcam, cam = read(webcam_url, 196608)
    embeds = [frame.get("src", "") for frame in BeautifulSoup(webcam, "html.parser").find_all("iframe")]
    webcamera = [src for src in embeds if "player.webcamera.pl" in src]
    portcam = "https://www.portgdansk.pl/port/kamery/"
    port_page, port_receipt = read(portcam, 196608)
    port_text = BeautifulSoup(port_page, "html.parser").get_text(" ", strip=True)
    return {"weather": {"station": selected[0]["POST"], "observations": observations,
                        "package": receipt, "column_header": header_receipt},
            "public_polish_vessel_directory": {"receipt": listed, "total": listing["meta"]["count"],
                                                "matching_four_resources": ports},
            "cameras": {"civilian_city_public_live_embeds": webcamera, "city_receipt": cam,
                        "port_stop_message_on_checked_page": "przekaz na żywo" in port_text
                        and "wstrzymany" in port_text, "port_receipt": port_receipt}}


def scene(item):
    name, concept = item
    payload, receipt = read(CMR + f"concepts/{concept}.json", 32768)
    entry = json.loads(payload)
    polygons = []
    for group in entry["polygons"]:
        for ring in group:
            vertices = [float(v) for v in ring.split()]
            polygons.append(Polygon(zip(vertices[1::2], vertices[::2])))
    if not all(polygon.is_valid for polygon in polygons):
        raise RuntimeError(f"{name}: invalid official polygon")
    product = entry.get("producer_granule_id", entry.get("title"))
    return name, {"receipt": receipt, "product": product, "concept": concept,
                  "utc": [entry["time_start"], entry["time_end"]]}, polygons


def berth_rows(first, last, limit):
    body = {"select": ",".join((CLOCK, DIRECTION, SHIP, BERTH, BERTH_TYPE)),
            "filter": f"{CLOCK}._ge='{first} 00:00:00'&{CLOCK}._lt='{last} 00:00:00'",
            "sort": CLOCK, "limit": limit}
    payload, receipt = read(CALLS, 65536, body=body)
    result = json.loads(payload)
    if result["total"] != len(result["data"]) or result["total_pages"] != 1:
        raise RuntimeError("Incomplete port results")
    return result["data"], {**receipt, "request_body": body}


def ordered_pairs(rows):
    by_ship = defaultdict(list)
    for row in rows:
        ship, berth, when = row.get(SHIP), row.get(BERTH), row.get(CLOCK)
        if not ship or not when:
            continue
        by_ship[ship].append((utc(when), row[DIRECTION], str(berth or "").casefold(), row[BERTH_TYPE]))
    pairs = set()
    for ship, entries in by_ship.items():
        entries.sort()
        for a, b in zip(entries, entries[1:]):
            if a[1] == "ATV" and b[1] == "ISV" and a[2] and a[2] == b[2] and a[3] == b[3] == "KRANT":
                pairs.add((ship, a[2], a[0], b[0]))
    return pairs


def evaluate(rows, day_rows, scenes, geometry, footprints):
    subscene = scenes["f02a_264937_vv"]["utc"]
    requested = {case: (utc(subscene[0]) + delta, utc(subscene[1]) + delta)
                 for case, delta in TIME_SHIFTS.items()}
    pairs = ordered_pairs(rows)
    cases = {case: {pair for pair in pairs if pair[2] < before and pair[3] > after}
             for case, (before, after) in requested.items()}
    same_pairs = set.intersection(*cases.values())
    berth_numbers = {pair[1] for pair in set.union(*cases.values())}
    if not berth_numbers <= geometry.keys():
        raise RuntimeError("Some observed port codes lack a mapped berth")
    place = {
        berth: sorted(name for name, polygons in footprints.items()
                      if any(polygon.covers(geometry[berth]) for polygon in polygons))
        for berth in sorted(berth_numbers)
    }
    same_and_supported = {pair for pair in same_pairs if "f02a_264937_vv" in place[pair[1]]
                          and "5996_raw" in place[pair[1]]}
    closest = {}
    for case, delta in TIME_SHIFTS.items():
        centre = utc(CENTRE) + delta
        event = min(day_rows, key=lambda row: abs((utc(row[CLOCK]) - centre).total_seconds()))
        closest[case] = {"abs_gap_s": abs((utc(event[CLOCK]) - centre).total_seconds()),
                         "direction_code": event[DIRECTION],
                         "within_15min_events": sum(abs((utc(row[CLOCK])-centre).total_seconds()) <= 900
                                                    for row in day_rows)}
    return {
        "event_count_one_day": len(day_rows), "event_day_directions": dict(Counter(r[DIRECTION] for r in day_rows)),
        "event_count_seven_days": len(rows),
        "event_window_second_fields": dict(Counter(utc(r[CLOCK]).second for r in rows)),
        "earliest_scene_reference": CENTRE,
        "closest_port_event_to_f02a_264937_midpoint": closest,
        "strict_matching_pairs_by_time_assumption": {case: len(records) for case, records in cases.items()},
        "stable_same_ship_same_berth_same_event_pair_count": len(same_pairs),
        "stable_pairs_with_raw_and_f02a_264937_vv_anchor_count": len(same_and_supported),
        "stable_bounded_berth_anchors": sorted({pair[1] for pair in same_and_supported}),
        "berth_map_coverage_by_product": place,
        "scoreable_ships_added": 0, "scoreable_water_sq_km_added": 0,
    }


def public_gate():
    body, proof = read(GATE + "ais/gate-statistics-data.php", 65536)
    data = json.loads(body)
    keys = ("schema", "timezone", "first_event_utc", "last_event_utc", "totals", "invalid_lines")
    return {"receipt": proof, **{key: data[key] for key in keys},
            "includes_5996": utc(data["first_event_utc"]) <= utc(CENTRE) <= utc(data["last_event_utc"])}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=8) as pool:
        poland = pool.submit(weather_and_poland)
        gate = pool.submit(public_gate)
        one = pool.submit(berth_rows, DAY, "2025-07-25", 80)
        seven = pool.submit(berth_rows, "2025-07-21", "2025-07-28", 500)
        map_request = pool.submit(read, BERTHS, 65536)
        scene_rows = list(pool.map(scene, SCENES.items()))
    scenes = {name: receipt for name, receipt, _ in scene_rows}
    footprints = {name: geometry for name, _, geometry in scene_rows}
    map_payload, map_receipt = map_request.result()
    anchors = {str(feature["properties"]["number"]).casefold(): shape(feature["geometry"])
               for feature in json.loads(map_payload)["features"]}
    if not all(isinstance(point, Point) for point in anchors.values()):
        raise RuntimeError("Port berth lookup is not point geometry")
    day_rows, day_request = one.result()
    window_rows, seven_request = seven.result()
    result = {
        "gdansk_115f": poland.result(),
        "klaipeda_5996": {
            "register_one_day": day_request, "register_seven_days": seven_request,
            "community_ais_gate_archive": gate.result(), "community_berth_map": map_receipt,
            "official_scenes": scenes,
            "metrics": evaluate(window_rows, day_rows, scenes, anchors, footprints),
        },
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

