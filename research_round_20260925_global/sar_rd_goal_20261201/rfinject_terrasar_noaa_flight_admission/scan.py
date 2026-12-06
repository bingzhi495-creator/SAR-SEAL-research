"""Screen public TerraSAR-X scene and NOAA flight indexes against published radar parents."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from time import sleep
from xml.etree import ElementTree as ET

from pyproj import Transformer
from bs4 import BeautifulSoup
import requests
import shapely
from shapely.geometry import box, shape
from shapely.ops import transform


HERE = Path(__file__).resolve().parent
REGISTRY = HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"
DLR = "https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/SUPERSITES"
NOAA = "https://noaa-eri-pds.s3.amazonaws.com/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CMR_COLLECTIONS = (
    "C2207506474-ESA", "C2119689619-ESA", "C2207458055-FEDEO", "C2207458064-FEDEO",
    "C2207457996-FEDEO", "C2207458066-FEDEO", "C2207458031-FEDEO", "C1965336822-ESA",
    "C2207498771-ESA", "C2204659595-CCMEO",
)
INPORT = "https://www.fisheries.noaa.gov/inport/item/"
EVENT_IDS = {
    "2023_Hurricane_Idalia": 70657, "2024_Hurricane_Francine": 73486,
    "2024_Hurricane_Helene": 73570, "2025_Hurricane_Erin": 77558, "2025_Texas_Flood": 76335,
}
CAP = 850_000
SPAN = timedelta(seconds=180)
AREA = Transformer.from_crs(4326, 6933, always_xy=True).transform


def get(url, params=None, field=None):
    for attempt in range(3):
        try:
            with requests.get(url, params=params, stream=True, auth=lambda value: value,
                              timeout=(7, 18), headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                data = response.raw.read(CAP + 1, decode_content=True)
                if len(data) > CAP:
                    raise ValueError("metadata exceeds the acquisition cap")
                receipt = dict(bytes=len(data), sha256=sha256(data).hexdigest(), http=response.status_code)
                if field:
                    receipt[field] = response.headers.get(field)
            return data, receipt
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def iso(time):
    return time.isoformat().replace("+00:00", "Z")


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def dlr_query(geo=None, first=None, last=None):
    params = {"f": "json", "limit": 50 if geo is not None else 1}
    if geo is not None:
        params.update(bbox=",".join(map(str, geo.bounds)), datetime=f"{iso(first)}/{iso(last)}")
    raw, receipt = get(DLR + "/items", params)
    record = json.loads(raw)
    features = record["features"]
    if record["type"] != "FeatureCollection" or record["numberReturned"] != len(features):
        raise ValueError("unexpected DLR feature count")
    if geo is not None and (record["numberMatched"] not in (None, len(features)) or len(features) >= 50 or
                            any(link["rel"] == "next" for link in record["links"])):
        raise ValueError("incomplete DLR result")
    return features, receipt


def dlr_control():
    features, source = dlr_query()
    one, = features
    p = one["properties"]
    moment = utc(p["datetime"]).replace(microsecond=0)
    geom = shape(one["geometry"])
    positive, positive_receipt = dlr_query(geom, moment - timedelta(seconds=2), moment + timedelta(seconds=2))
    negative, negative_receipt = dlr_query(geom, utc("1990-01-01T00:00:00Z"), utc("1990-01-01T00:05:00Z"))
    if one["id"] not in {item["id"] for item in positive} or negative:
        raise ValueError("DLR time-and-space controls failed")
    return dict(source=source, returned_item=one["id"], acquisition_utc=p["datetime"],
                positive=positive_receipt, positive_hits=len(positive), negative=negative_receipt, negative_hits=0)


def dlr_parent(case):
    name, parent, wet, first, last = case
    out = {"intersections": []}
    try:
        features, receipt = dlr_query(parent, first - SPAN, last + SPAN)
        out.update(returned=len(features), receipt=receipt)
        for item in features:
            p = item["properties"]
            start = utc(p.get("start_datetime") or p["datetime"])
            stop = utc(p.get("end_datetime") or p["datetime"])
            if stop < first - SPAN or start > last + SPAN:
                continue
            tile = shapely.make_valid(shape(item["geometry"]))
            overlap = parent.intersection(tile)
            if overlap.area <= 0:
                continue
            out["intersections"].append(dict(item=item["id"], start_utc=iso(start), stop_utc=iso(stop),
                evidence_time="catalogue_only", geometry="catalogue_polygon", assets=sorted(item.get("assets", {})),
                overlap_km2=round(transform(AREA, overlap).area / 1e6, 6),
                overlap_water_km2=round(transform(AREA, wet.intersection(tile)).area / 1e6, 6),
                coincident_without_pad=start <= last and stop >= first,
                seconds_away=max(0., (start - last).total_seconds(), (first - stop).total_seconds())))
    except (requests.RequestException, TimeoutError, ValueError, KeyError) as error:
        out["error"] = str(error)[:180]
    return name, out


def cmr_status(collection):
    raw, receipt = get(CMR, {"collection_concept_id": collection, "page_size": 1}, field="CMR-Hits")
    return collection, dict(receipt=receipt, anonymous_returned_entries=len(json.loads(raw)["feed"]["entry"]))


def list_noaa(prefix=None):
    params = {"list-type": 2, "delimiter": "/"}
    if prefix:
        params["prefix"] = prefix
    raw, receipt = get(NOAA, params)
    root = ET.fromstring(raw)
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError("NOAA prefix list is not complete")
    return [x.findtext("{*}Prefix") for x in root.findall("{*}CommonPrefixes")], receipt


def flight_day(folder):
    short = folder.rstrip("/").split("/")[-1]
    match = re.match(r"(20\d{2}[01]\d[0-3]\d)[a-z](?:[_-]|$)", short, re.I)
    if match:
        return datetime.strptime(match.group(1), "%Y%m%d").replace(tzinfo=timezone.utc)
    return None


def noaa_event(prefix):
    folders, receipt = list_noaa(prefix)
    dated = {name: flight_day(name) for name in folders if flight_day(name) is not None}
    undated = [name for name in folders if name not in dated and not name.endswith("/downloads/")]
    return prefix, receipt, dated, undated


def noaa_bounds(event):
    item = EVENT_IDS[event]
    raw, receipt = get(INPORT + str(item))
    soup = BeautifulSoup(raw, "html.parser")
    matched = [(label.get_text(strip=True)[0], float(label.find_next_sibling("td").get_text(strip=True)))
               for label in soup.find_all("th") if re.fullmatch("[WENS]° Bound:", label.get_text(strip=True))]
    if not matched or len(matched) % 4:
        raise ValueError("Missing official NOAA geographic bounds")
    boxes = []
    for i in range(0, len(matched), 4):
        coordinates = dict(matched[i:i+4])
        if not (coordinates["W"] < coordinates["E"] and coordinates["S"] < coordinates["N"]):
            raise ValueError("Invalid NOAA event bounds")
        boxes.append(box(coordinates["W"], coordinates["S"], coordinates["E"], coordinates["N"]))
    return item, receipt, boxes



def integrated(cache):
    old = runpy.run_path(str(REGISTRY))
    source = old["registry"](cache)
    ocean, = json.loads((cache / "ocean.json").read_bytes())["features"]
    mask = shapely.make_valid(shapely.make_valid(shape(ocean["geometry"])).simplify(.025, preserve_topology=True))
    radar = []
    for name, parent in sorted(source.items()):
        _, first, last = old["parse"](name)
        radar.append((name, parent, parent.intersection(mask), old["utc"](first), old["utc"](last)))
    root_folders, root_receipt = list_noaa()
    noaa_events = [name for name in root_folders if 2019 <= int(name[:4]) <= 2025]
    meta, meta_receipt = get(DLR, {"f": "json"})
    meta = json.loads(meta)
    with ThreadPoolExecutor(8) as pool:
        control = pool.submit(dlr_control)
        noaa = [pool.submit(noaa_event, name) for name in noaa_events]
        cmr = [pool.submit(cmr_status, coll) for coll in CMR_COLLECTIONS]
        dlr_rows = dict(pool.map(dlr_parent, radar))
        noaa = [future.result() for future in noaa]
        cmr = dict(future.result() for future in cmr)
        control = control.result()
    potential = []
    for _, _, dated, _ in noaa:
        for flight, day in dated.items():
            end = day + timedelta(hours=36)
            for name, _, wet, first, last in radar:
                if last + SPAN >= day and first - SPAN <= end:
                    potential.append(dict(radar=name, folder=flight, folder_nominal_day=iso(day),
                                          radar_nominal_ocean=not wet.is_empty))
    official_bounds = {}
    radar_by_name = {case[0]: case[1] for case in radar}
    for event in sorted({row["folder"].split("/", 1)[0] for row in potential}):
        item, receipt, boxes = noaa_bounds(event)
        official_bounds[event] = dict(item=item, receipt=receipt, boxes=[list(b.bounds) for b in boxes])
        for row in potential:
            if row["folder"].split("/", 1)[0] == event:
                parent = radar_by_name[row["radar"]]
                row["radar_bbox"] = list(parent.bounds)
                row["event_geographic_intersection"] = any(parent.intersects(b) for b in boxes)
    return dict(complete_raw_parents=len(radar), time_pad_seconds=int(SPAN.total_seconds()),
                dlr_collection=dict(id=meta["id"], title=meta["title"], license=meta["license"],
                                    receipt=meta_receipt), dlr_control=control, dlr_parent_rows=dlr_rows,
                catalogues_unavailable_with_public_granules=cmr, noaa_root=root_receipt,
                noaa_events={name: dict(receipt=receipt, dated={k: iso(v) for k, v in dated.items()}, undated=undated)
                             for name, receipt, dated, undated in noaa},
                noaa_conservative_time_candidates=potential, noaa_official_event_bounds=official_bounds,
                dlr_catalogue_candidates=sum(v.get("returned", 0) for v in dlr_rows.values()),
                dlr_case_failures=[k for k, v in dlr_rows.items() if "error" in v],
                dlr_exact_intersections=sum(len(v["intersections"]) for v in dlr_rows.values()),
                dlr_exact_ocean_intersections=sum(row["overlap_water_km2"] > 0 for value in dlr_rows.values()
                                                  for row in value["intersections"]),
                noaa_dated_folders=sum(len(dated) for _, _, dated, _ in noaa),
                noaa_undated_folders=sum(len(undated) for _, _, _, undated in noaa),
                formal_score=False, newly_verified_water_km2=0, pixel_bytes=0, radar_signal_bytes=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = integrated(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n").encode())
    print(json.dumps({k: v for k, v in result.items() if k.startswith(("noaa_dated", "noaa_undated",
                     "noaa_conservative", "dlr_catalogue_candidates", "dlr_exact", "dlr_case_failures"))}), flush=True)


if __name__ == "__main__":
    main()