"""Verify public Valencia archive and Sentinel-1C IW official catalog, recording only aggregates."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
import json
import re

import requests
from bs4 import BeautifulSoup
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RAW = "S1C_IW_RAW__0SDV_20250505T180145_20250505T180218_002199_004AB4_1F23"
PORT = "https://www.valenciaportpcs.net/portcalls/Search/SearchResult"
PORT_PUBLIC = "https://www.valenciaportpcs.net/PortCalls/Search/Util?isHistoric=true&lang=es&portOfValencia=true"
PORT_GUIDE = "https://www.valenciaport.com/en/port-authority-valencia/infrastructure/port-maps/"
DETAIL = "https://www.valenciaportpcs.net/portcalls/Details/PortCall/"
BURST_COLL = "C2709161906-ASF"
TARGET_BURSTS = {"G3522283249-ASF", "G3522283156-ASF"}
IW_TIME = ("2025-05-05T18:01:42Z", "2025-05-05T18:02:21Z")
PORT_DIAGNOSTIC_RECTANGLE = (-.365, 39.42, -.284, 39.49)
A = "2025-05-05T18:01:50.352Z"
B = "2025-05-05T18:01:56.228Z"
PORT_QUERY = dict(IsHistoricRequest=True, HistoricYear=2025, HistoricMonth=5, PortOfValencia=True,
                  PortOfSagunto=False, PortOfGandia=False, StatusPRV=False, StatusAUT=False,
                  StatusOPE=False, StatusFIN=True)


def session():
    s = requests.Session()
    s.trust_env = False
    return s


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def get_json(url, cap, params):
    with session() as client:
        with client.get(url, params=params, timeout=(8, 15), stream=True) as reply:
            reply.raise_for_status()
            data = reply.raw.read(cap + 1, decode_content=True)
            assert len(data) <= cap
    return json.loads(data), dict(bytes=len(data), sha256=sha256(data).hexdigest())


def geometry(row):
    polygons = []
    for group in row["polygons"]:
        for ring in group:
            sequence = list(map(float, ring.split()))
            points = [(lon, lat) for lat, lon in zip(sequence[::2], sequence[1::2])]
            polygon = Polygon(points)
            assert polygon.is_valid and len(points) >= 4
            polygons.append(polygon)
    return unary_union(polygons)


def catalog():
    raw_data, raw_receipt = get_json(CMR, 200000, {"provider":"ASF","producer_granule_id":RAW})
    burst_data, burst_receipt = get_json(CMR, 250000, dict(collection_concept_id=BURST_COLL,
        temporal=",".join(IW_TIME), bounding_box="-0.42,39.39,-0.21,39.52", page_size=25))
    source, = [r for r in raw_data["feed"]["entry"] if r["title"] == RAW + "-RAW"]
    assert source["id"] == "G3522241517-ASF"
    vh = [r for r in burst_data["feed"]["entry"] if r["id"] in TARGET_BURSTS]
    assert len(vh) == 2 and all("_IW3_" in r["title"] and "_VH_8FE2-" in r["title"] for r in vh)
    assert min(x["time_start"] for x in vh) == A and max(x["time_end"] for x in vh) == B
    port = box(*PORT_DIAGNOSTIC_RECTANGLE)
    port_center = port.centroid
    items = []
    for r in sorted(vh, key=lambda row: row["time_start"]):
        g = geometry(r).intersection(geometry(source))
        items.append(dict(concept_id=r["id"], title=r["title"], times_utc=[r["time_start"],r["time_end"]],
                          nominal_contains_port_center=g.covers(port_center),
                          diagnostic_rect_intersection_fraction=g.intersection(port).area / port.area))
    assert all(item["diagnostic_rect_intersection_fraction"] > 0 for item in items)
    return dict(raw_concept=source["id"], raw_title=source["title"],
        raw_start_stop_utc=[source["time_start"], source["time_end"]],
        raw_nominal_bbox_wsen=geometry(source).bounds, bursts=items, cmr_url=CMR,
        cmr_return_bytes_sha_raw=raw_receipt, cmr_return_bytes_sha_iw3=burst_receipt,
        approximate_port_diagnostic_rectangle=PORT_DIAGNOSTIC_RECTANGLE,
        geometry_semantics="Nominal catalog overlap with a diagnostic rectangle, not ship locations or antenna support")


def parse_milliseconds(value):
    found = re.fullmatch(r"/Date\((\d+)(?:[+-]\d{4})?\)/", value or "")
    return datetime.fromtimestamp(int(found.group(1)) / 1000, timezone.utc) if found else None


def watch_details(row):
    with session() as client:
        with client.get(DETAIL + row["PortCall"], timeout=(6, 9), stream=True) as response:
            body = response.raw.read(70001, decode_content=True)
            assert len(body) <= 70000
            text = BeautifulSoup(body, "html.parser").get_text(" ", strip=True)
            return dict(response_status=response.status_code,
                        redirected_to_contact_login=any(t in urlsplit(response.url).path.lower()
                                                        for t in ("login","account")),
                        login_ui=("Usuario" in text and "Contraseña" in text)
                                 or ("User name" in text and "Password" in text))


def port_archive():
    with session() as client:
        with client.post(PORT, json=PORT_QUERY, headers={"Referer":PORT_PUBLIC,"X-Requested-With":"XMLHttpRequest"},
                         timeout=(8, 15), stream=True) as reply:
            reply.raise_for_status()
            raw = reply.raw.read(700001, decode_content=True)
            assert len(raw) <= 700000
            status = reply.status_code
    text = raw.decode("utf-8")
    assert "Mayo 2025, Puerto = (Valencia), Estado = (Finalizada)" in text
    for field in ("TimeArrival", "TimeDeparture"):
        assert re.search(rf"\$\{{{field}Type\}}\s*==\s*1\s*\}}\}}<span class=.actual-date.", text)
    start = text.index('dataSource: {"Records":') + len("dataSource: ")
    rows = json.JSONDecoder().raw_decode(text[start:])[0]["Records"]
    assert all(row["DestinationPortUnlocode"] == "ESVLC" and row["StatusCode"] == "FIN" for row in rows)
    active = []
    events = []
    bad_order = 0
    for row in rows:
        if (row["TimeArrivalType"], row["TimeDepartureType"]) != (1, 1):
            continue
        arrival = parse_milliseconds(row["TimeArrival"])
        departure = parse_milliseconds(row["TimeDeparture"])
        if arrival is None or departure is None or departure < arrival:
            bad_order += 1
            continue
        if arrival <= utc(A) and departure >= utc(B):
            active.append(row)
        events.append((arrival, departure))
    assert len({r["PortCall"] for r in active}) == len(active) and len(active) > 0
    selected = [row for row in active if row["Terminal"]][:4]
    with ThreadPoolExecutor(4) as pool:
        responses = list(pool.map(watch_details, selected))
    matched = dict()
    for minutes in (0, 2, 120):
        span = timedelta(minutes=minutes)
        matched[str(minutes)] = sum(b <= utc(A) - span and e >= utc(B) + span for b,e in events)
    return dict(anonymous_transport_http=status, longitude_latitude_available=False, port="ESVLC",
                period_year_month="2025-05", bytes=len(raw), sha256=sha256(raw).hexdigest(),
                query_url=PORT, browser_url=PORT_PUBLIC, port_map_url=PORT_GUIDE,
                finalized_month_rows=len(rows), actual_type1_and_valid_month_rows=len(events),
                excluded_type1_invalid_time_order_rows=bad_order,
                full_port_burst_interval_utc=[A,B], all_actual_open_calls=len(active),
                distinct_vessel_field_values=len({r["Vessel"] for r in active}),
                eligible_calls_by_extra_margin_min=matched,
                terminal_nonempty=sum(bool(r["Terminal"]) for r in active),
                distinct_nonempty_terminal_labels=len({r["Terminal"] for r in active if r["Terminal"]}),
                terminal_detail_read_attempts=len(responses), details_with_login_ui=sum(r["login_ui"] for r in responses),
                administrative_reference_only=True, individual_rows_saved=0, individual_ids_saved=0,
                semantics="Actual port arrival-to-departure intervals bracket both burst clocks; no direct AIS trajectory")


def run():
    with ThreadPoolExecutor(2) as pool:
        futures = {"catalog":pool.submit(catalog), "appointment_archive":pool.submit(port_archive)}
        record = {n: f.result() for n, f in futures.items()}
    with (HERE / "valencia_reference.json").open("x", encoding="utf-8") as handle:
        json.dump(record, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    run()

