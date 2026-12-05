"""Reproduce the D3C7 Galway archive checks without storing photographs or tracks."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import fitz
from pyproj import Transformer
import requests
from shapely.geometry import Point, Polygon
from shapely.ops import transform, unary_union


RAW = "S1A_IW_RAW__0SDV_20240713T182326_20240713T182358_054746_06AA71_D3C7"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
PORT = "https://theportofgalway.ie/location-of-the-port-of-galway/"
PIER = "https://www.galway.ie/sites/default/files/2025-06/Appendix%206%20Record%20of%20Protected%20Structures.pdf#page=359"
EPA = "https://leap.epa.ie/docs/f882c689-4b6d-45fd-a958-edc462ddaf5b.pdf"
FARSON = "https://www.farsondigitalwatercams.com/locations/galway-city"
FARSON_NETWORK = "https://www.farsondigitalwatercams.com/ireland/locations"
FARSON_LEGACY = "https://www.farsondigitalwatercams.com/live-webcams/ireland/Galway-Harbour/Galway-City"
EVENT = "https://tuairisc.ie/feile-mhic-dara-the-bear-padraig-jack-agus-na-leideanna-ata-sna-clocha/"
WHIDDY = "https://www.sportireland.ie/outdoors/walking/trails/sheeps-head-whiddy-island-loop"
PHOTO = "https://www.flickr.com/photos/84069450%40N03/"
POINTS = {"galway_port": Point(-9-3/60, 53+16/60), "mace_pier": Point(
    *Transformer.from_crs(29903, 4326, always_xy=True).transform(74161, 231573)),
    "whiddy_public_ferry_marker": Point(-9.491444, 51.688194)}
METRES = Transformer.from_crs(4326, 32629, always_xy=True).transform


def fetch(endpoint, max_bytes, **query):
    request_url = requests.Request("GET", endpoint, params=query).prepare().url
    try:
        with requests.get(endpoint, params=query, auth=lambda request: request, timeout=(8, 12),
                          stream=True, headers={"Accept-Encoding": "identity"}) as response:
            payload = response.raw.read(max_bytes + 1, decode_content=True)
            complete = len(payload) <= max_bytes
            proof = dict(url=request_url, status=response.status_code, bytes=len(payload),
                         complete_body=complete, sha256=sha256(payload).hexdigest())
            return (payload if response.status_code == 200 and complete else None), proof
    except requests.exceptions.RequestException as error:
        return None, dict(url=request_url, status=None, error=type(error).__name__)


def clock(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def footprint(item):
    rings = []
    for rings_in_group in item["polygons"]:
        for ring in rings_in_group:
            lat_lon = [float(number) for number in ring.split()]
            rings.append(Polygon(zip(lat_lon[1::2], lat_lon[::2])))
    geometry = unary_union(rings)
    if not geometry.is_valid or geometry.is_empty:
        raise ValueError("CMR geometry is invalid")
    return geometry


def radar():
    payload, receipt = fetch(CMR, 60_000, provider="ASF", producer_granule_id=RAW, page_size=10)
    items = json.loads(payload)["feed"]["entry"]
    if len(items) != 2 or any(item["producer_granule_id"] != RAW for item in items):
        raise ValueError("D3C7 catalogue identity changed")
    parent = footprint(items[0])
    start, stop = (clock(items[0][key]) for key in ("time_start", "time_end"))
    if any(not parent.equals(footprint(item)) or (start, stop) != tuple(
       clock(item[key]) for key in ("time_start", "time_end")) for item in items):
        raise ValueError("Catalogue geometries or clock disagree")
    return transform(METRES, parent), start, stop, dict(
        id=RAW, cmr_ids=[item["id"] for item in items], source=receipt,
        utc=[start.isoformat(), stop.isoformat()],
        dublin_local=[t.astimezone(ZoneInfo("Europe/Dublin")).isoformat() for t in (start, stop)])


def burst_check(name, point, start, stop):
    payload, receipt = fetch(CMR, 400_000, collection_concept_id="C2709161906-ASF", page_size=200,
        temporal=",".join(t.isoformat() for t in (start-timedelta(minutes=1),stop+timedelta(minutes=1))),
        bounding_box=",".join(str(v) for v in (point.x-.04,point.y-.04,point.x+.04,point.y+.04)))
    if payload is None:
        return name, dict(receipt=receipt, intersecting_same_datatake_burst_records=None)
    rows = json.loads(payload)["feed"]["entry"]
    if len(rows) >= 200:
        raise ValueError("Catalogue request reached page cap")
    matches = []
    for item in rows:
        if not any("_054746_06AA71_" in link.get("href","") for link in item.get("links", [])):
            continue
        if not footprint(item).covers(point):
            continue
        lower, upper = (clock(item[key]) for key in ("time_start", "time_end"))
        matches.append(dict(id=item["id"], burst=item["title"], overlaps_parent_clock=lower <= stop and upper >= start,
                            acquisition_utc=[lower.isoformat(), upper.isoformat()]))
    return name, dict(receipt=receipt, returned_entries=len(rows), intersecting_same_datatake_burst_records=matches)


def epa_check(parent):
    payload, receipt = fetch(EPA, 500_000)
    if payload is None:
        return dict(receipt=receipt, rows=None)
    with fitz.open(stream=payload, filetype="pdf") as doc:
        page = doc[4].get_text()
    dates = re.findall(r"\b\d{2}/\d{2}/2024\b", page)
    coords = re.findall(r"(\d{2})\s*[°º]\s*(\d{2}\.\d+)\s*['’′]?\s*N\s*,?\s*"
                        r"(\d{2})\s*[°º]\s*(\d{2}\.\d+)\s*['’′]?\s*W", page, flags=re.I)
    locations = [Point(-(int(w) + float(mw)/60),int(n) + float(mn)/60) for n,mn,w,mw in coords]
    return dict(receipt=receipt, dates_from_register=sorted(set(dates)), dates_count=len(dates),
        explicit_rtk_dgps="RTK/DGPS" in page, rows_on_2024_07_13=dates.count("13/07/2024"),
        parseable_position_fields=len(locations), unique_position_fields=len(set(locations)),
        inside_raw_position_fields=sum(parent.covers(transform(METRES, point)) for point in locations),
        nearest_reported_position_to_raw_km=round(min(parent.distance(transform(METRES, point))
                                                for point in locations)/1000,3) if locations else None)


def photo_check(public_photo_id):
    page, receipt = fetch(PHOTO+public_photo_id+"/", 580_000)
    time = None
    if page is not None:
        match = re.search(rb'"dateTaken":"([^"]+)","datePosted":"[^"]+","id":"'+
                          public_photo_id.encode()+rb'"',page)
        time = match.group(1).decode() if match is not None else None
    return dict(receipt=receipt, stated_capture_time=time, timezone_verified=False,
                known_locality="Whiddy Island, Bantry Bay")


def camera_check(url):
    page, receipt = fetch(url, 80_000)
    if page is None:
        return dict(receipt=receipt, target_frame_delivered=False)
    return dict(receipt=receipt, target_frame_delivered=False,
                public_page_mentions_archive=bool(re.search(rb"view archive|archive availability",page,re.I)),
                public_page_contains_target_date=b"2024-07-13" in page)


def main():
    parent, start, stop, raw = radar()
    locations = {name:dict(nominal_raw_contains_reference=parent.covers(transform(METRES, point)),
                distance_to_nominal_raw_edge_km=round(parent.boundary.distance(transform(METRES, point))/1000,3),
                raw_contains_1km_reference_buffer=parent.covers(transform(METRES,point).buffer(1000)))
                for name, point in POINTS.items()}
    with ThreadPoolExecutor(max_workers=8) as pool:
        bursts = [pool.submit(burst_check,name,POINTS[name],start,stop) for name in ("galway_port","mace_pier")]
        cameras = [pool.submit(camera_check,url) for url in (FARSON,FARSON_NETWORK,FARSON_LEGACY)]
        photos = [pool.submit(photo_check,ident) for ident in ("53889408559","53889069601")]
        epa = pool.submit(epa_check,parent)
        archive_index = pool.submit(fetch,"https://web.archive.org/cdx/search/cdx", 60_000, url=FARSON_LEGACY,
            **{"from":"20240713","to":"20240713","output":"json","filter":"statuscode:200"})
        schedule = start.astimezone(ZoneInfo("Europe/Dublin")).replace(hour=13,minute=0,second=0,microsecond=0)
        archive_data, archive_receipt = archive_index.result()
        archive_entries = None
        if archive_data:
            try:
                rows = json.loads(archive_data)
                archive_entries = max(0,len(rows)-1)
            except (ValueError,TypeError):
                pass
        grounds = dict(raw=raw, named_reference_geometry=locations, point_sources=[PORT,PIER,WHIDDY],
            bursts=dict(future.result() for future in bursts), camera_public_pages=[future.result() for future in cameras],
            event=dict(source=EVENT, scheduled_local=schedule.isoformat(), start_to_raw_start_seconds=(start-schedule).total_seconds(),
                       actual_occupancy_at_raw_time_verified=False),
            archive_index=dict(receipt=archive_receipt, indexed_same_day_page_captures=archive_entries,
                               successful_target_camera_frames=0),
            candidate_photos=[future.result() for future in photos], epa_rtk_dgps=epa.result(),
            admitted_new_independent_labels=0, co_observed_water_area_km2=None, scored=False)
    Path(__file__).with_name("receipt.json").write_text(
        json.dumps(grounds, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
