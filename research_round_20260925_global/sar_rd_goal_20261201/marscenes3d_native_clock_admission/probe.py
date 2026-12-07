"""Check public MarScenes3D acquisition windows against physical Sentinel-1 IW RAW."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

import requests
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
REGISTRY = HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"
PAPER = "10.1038/s41597-026-08704-z"
DATASET = "10.57760/sciencedb.35872"
COMMIT = "c953a206d6d1060e7b0e58a9e0958e1ebe85e72b"
BOUNDS = (121.6, 29.0, 124.0, 31.5)
DAYS = ("2024-08-23", "2024-08-24")
MAX_BODY = 900_000
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
FRAME_EXAMPLE = 1724390552836821915


def get(url, params=None):
    with requests.get(url, params=params, stream=True, auth=lambda request: request,
                      timeout=(8, 20), headers={"Accept-Encoding": "identity"}) as reply:
        reply.raise_for_status()
        body = reply.raw.read(MAX_BODY + 1, decode_content=True)
        if len(body) > MAX_BODY:
            raise ValueError(f"Public metadata read limit exceeded for {url}")
        return body, {"url": reply.url, "http": reply.status_code, "bytes": len(body),
                      "cmr_hits": reply.headers.get("CMR-Hits"), "sha256": sha256(body).hexdigest()}


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def iso(time):
    return time.isoformat().replace("+00:00", "Z")


def campaign_windows():
    return [(utc(day + "T01:30:00Z"), utc(day + "T09:30:00Z")) for day in DAYS]


def gap(a, b, start, stop):
    return max(0, (a - stop).total_seconds(), (start - b).total_seconds())


def rfjoin(cache):
    source = runpy.run_path(str(REGISTRY))
    registry = source["registry"](cache)
    area = box(*BOUNDS)
    windows = campaign_windows()
    clock = []
    regions = []
    same_day = 0
    for name, footprint in registry.items():
        _, start, stop = source["parse"](name)
        start, stop = source["utc"](start), source["utc"](stop)
        seconds = min(gap(a, b, start, stop) for a, b in windows)
        clock.append((seconds, name))
        if any(a.date() <= start.date() <= b.date() for a, b in windows):
            same_day += 1
        regions.append((footprint.distance(area), name))
    return {"verified_parents": len(registry), "same_utc_calendar_day_parents": same_day,
            "within_180_s": sum(delay <= 180 for delay, _ in clock),
            "footprint_intersections_any_date": sum(distance == 0 for distance, _ in regions),
            "closest_by_time": min(clock), "closest_by_geometry_planar_degrees": min(regions)}


def cdse(start, stop):
    lo_x, lo_y, hi_x, hi_y = BOUNDS
    polygon = f"POLYGON(({lo_x} {lo_y},{hi_x} {lo_y},{hi_x} {hi_y},{lo_x} {hi_y},{lo_x} {lo_y}))"
    selection = ("Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW__0') "
                 f"and OData.CSC.Intersects(area=geography'SRID=4326;{polygon}') "
                 f"and ContentDate/Start ge {iso(start)} and ContentDate/Start lt {iso(stop)}")
    payload, receipt = get(CDSE, {"$filter": selection, "$select": "Name,Id,ContentDate", "$top": 60})
    contents = json.loads(payload)
    if contents.get("@odata.nextLink"):
        raise ValueError("CDSE query was paginated")
    rows = [{"name": row["Name"].removesuffix(".SAFE"), "start": row["ContentDate"]["Start"],
             "end": row["ContentDate"]["End"]} for row in contents["value"]]
    return {"receipt": receipt, "records": len(rows), "products": sorted(rows, key=lambda row: row["start"])}


def cmr(start, stop):
    payload, receipt = get(CMR, {"provider": "ASF", "granule_ur": "S1*_IW_RAW*",
                                  "options[granule_ur][pattern]": "true",
                                  "temporal": f"{iso(start)},{iso(stop)}",
                                  "bounding_box": ",".join(map(str, BOUNDS)), "page_size": 60})
    items = json.loads(payload)["items"]
    if len(items) != int(receipt["cmr_hits"]):
        raise ValueError("ASF query was paginated")
    rows = []
    names = []
    for item in items:
        granule = item["umm"]
        name = granule["GranuleUR"]
        names.append(name)
        if name.endswith("-RAW"):
            time_range = granule["TemporalExtent"]["RangeDateTime"]
            rows.append({"name": name.removesuffix("-RAW"), "start": time_range["BeginningDateTime"],
                         "end": time_range["EndingDateTime"]})
    return {"receipt": receipt, "records": len(items), "granule_labels": sorted(names),
            "products": sorted(rows, key=lambda row: row["start"])}


def publication():
    body, citation = get(f"https://api.crossref.org/works/{PAPER}")
    citation["paper_online_date"] = json.loads(body)["message"]["published"]["date-parts"][0]
    body, dataset = get(f"https://api.datacite.org/dois/{DATASET}")
    attributes = json.loads(body)["data"]["attributes"]
    dataset["metadata"] = {name: attributes.get(name) for name in ("version", "rightsList", "sizes", "geoLocations", "contentUrl")}
    body, landing = get(attributes["url"])
    landing["dataset_page_contains_doi"] = DATASET.encode() in body
    body, tree = get(f"https://api.github.com/repos/wyt1004/MarScenes3D/git/trees/{COMMIT}", {"recursive": 1})
    files = json.loads(body)
    if files["truncated"] or files["sha"] != COMMIT:
        raise ValueError("Unexpected code snapshot")
    paths = [item["path"] for item in files["tree"] if item["type"] == "blob"]
    tree["blob_count"] = len(paths)
    tree["nanosecond_filename_count"] = sum(bool(re.search(r"(?<!\d)17\d{17}(?!\d)", path)) for path in paths)
    sec, ns = divmod(FRAME_EXAMPLE, 10**9)
    stamp = datetime.fromtimestamp(sec, tz=timezone.utc)
    return {"paper_record": citation, "dataset_doi_record": dataset, "publisher_landing": landing,
            "code_snapshot": tree, "paper_frame_example_ns": FRAME_EXAMPLE,
            "paper_frame_example_utc": stamp.strftime("%Y-%m-%dT%H:%M:%S") + f".{ns:09d}Z"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Existing ordinary verified 145 RAW catalogue footprint cache")
    parser.add_argument("--output", type=Path, default=HERE / "receipt.json")
    args = parser.parse_args()
    control = utc("2024-08-21T00:00:00Z"), utc("2024-08-27T00:00:00Z")
    periods = []
    for day, (start, stop) in zip(DAYS, campaign_windows()):
        midnight = utc(day + "T00:00:00Z")
        periods.extend([(day + "_campaign_with_pad", start - timedelta(seconds=180), stop + timedelta(seconds=180)),
                        (day + "_whole_day", midnight, midnight + timedelta(days=1))])
    periods.append(("same_region_wider_positive_control", *control))
    with ThreadPoolExecutor(max_workers=8) as executor:
        queries = [(label, executor.submit(cdse, start, stop), executor.submit(cmr, start, stop)) for label, start, stop in periods]
        source = executor.submit(publication)
        known = executor.submit(rfjoin, args.cache)
    comparison = {label: {"cdse": cop.result(), "asf": nasa.result()} for label, cop, nasa in queries}
    cop = comparison["same_region_wider_positive_control"]["cdse"]["products"]
    nasa = comparison["same_region_wider_positive_control"]["asf"]["products"]
    if not cop or {row["name"] for row in cop} != {row["name"] for row in nasa}:
        raise ValueError("Cross-catalogue positive control did not return the same physical products")
    gap_s = min(gap(a, b, utc(row["start"]), utc(row["end"])) for a, b in campaign_windows() for row in nasa)
    out = {"campaign_windows_utc": [[iso(a), iso(b)] for a, b in campaign_windows()],
           "region_bbox_wgs84": BOUNDS, "rfjoin": known.result(), "publications": source.result(),
           "official_raw_catalogues": comparison, "positive_control_minimum_gap_s": gap_s}
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
