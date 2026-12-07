"""Audit independently instrumented civilian Boston vessel sessions against IW L0."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import json
import re

from bs4 import BeautifulSoup
import requests
from shapely.geometry import Polygon, box, shape


MIT = "https://seagrant.mit.edu/auvlab-datasets-marine-perception-2-3/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
BOSTON = (-71.15, 42.25, -70.75, 42.49)
AREA = box(*BOSTON)
DATE_LINE = re.compile(r"This dataset was collected on (\d{4})/(\d{2})/(\d{2})", re.I)
EPOCH_PAIR = re.compile(r"epoch\s+(\d{10})\s+to\s+(\d{10})", re.I)
STUDY_SITE = "Charles River and Boston Harbor"


def read(url, *, limit, params=None):
    with requests.get(url, timeout=(7, 17), stream=True, auth=lambda request: request,
                      headers={"Accept-Encoding": "identity"}, params=params) as response:
        body = response.raw.read(limit + 1, decode_content=True)
        if response.status_code != 200 or len(body) > limit:
            raise RuntimeError(f"Invalid anonymous metadata response {response.status_code} from {url}")
        return body, {"bytes": len(body), "sha256": sha256(body).hexdigest(),
                      "url": response.url, "hits": response.headers.get("CMR-Hits")}


def author_observations():
    body, source = read(MIT, limit=650_000)
    root = BeautifulSoup(body, "html.parser", from_encoding="utf-8")
    sessions = {}
    for detail in root.find_all("details"):
        title = detail.find("summary").get_text(" ", strip=True)
        text = detail.get_text(" ", strip=True)
        date = DATE_LINE.search(text)
        if not date:
            continue
        day = "-".join(date.groups())
        stamps = [tuple(map(int, match)) for match in EPOCH_PAIR.findall(text)]
        if stamps and (min(stamps)[0] >= max(stamps)[-1]
                       or any(utc(x)[:10] != day for interval in stamps for x in interval)):
            raise ValueError(f"Author POSIX clock inconsistent with the stated campaign day {day}")
        sessions[title.split(" ::", 1)[0]] = {"utc_date": day, "epoch_intervals": sorted(set(stamps)),
             "independent_target_gps_described": "independent GPS position of two sailboats" in text,
             "published_numeric_epoch_intervals": len(set(stamps))}
    if len(sessions) < 30 or sum(x["independent_target_gps_described"] for x in sessions.values()) != 5:
        raise ValueError("Author website structure or known GPS-backed subset changed")
    return sessions, source


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def timestamp(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def known_inventory(cache):
    parents = {}
    for path in cache.glob("cmr[0-9]*.json"):
        for product, row in json.loads(path.read_bytes()).items():
            parents[product] = Polygon(row["points"][0])
    for row in json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]:
        parents[row["Name"].removesuffix(".SAFE")] = shape(row["GeoFootprint"])
    if len(parents) != 145:
        raise ValueError("Expected the 145 previously established public IW science archive entries")
    return {"known_RFinject_native_parents": len(parents), "intersections": sorted(
        name for name, region in parents.items() if region.intersects(AREA))}


def catalogues(day):
    start = day + "T00:00:00Z"
    stop = (datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat() + "T00:00:00Z"
    common = {"provider": "ASF", "producer_granule_id": "S1*_IW_RAW*", "temporal": f"{start},{stop}",
              "options[producer_granule_id][pattern]": "true", "bounding_box": ",".join(map(str, BOSTON)),
              "page_size": 40}
    cmr_body, cmr_source = read(CMR, params=common, limit=150_000)
    cmr_items = json.loads(cmr_body)["feed"]["entry"]
    if int(cmr_source["hits"]) != len(cmr_items):
        raise ValueError("CMR results require pagination")
    cmr = {entry["title"].removesuffix("-RAW"): entry["id"]
           for entry in cmr_items if entry["title"].endswith("-RAW")}
    polygon = ",".join(f"{lon} {lat}" for lon, lat in AREA.exterior.coords)
    select = {"$filter": "Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') "
                         f"and ContentDate/Start ge {start} and ContentDate/Start lt {stop} "
                         f"and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({polygon}))')",
              "$select": "Id,Name,ContentDate,GeoFootprint", "$top": 40}
    cdse_body, cdse_source = read(CDSE, params=select, limit=150_000)
    cdse = json.loads(cdse_body)
    if "@odata.nextLink" in cdse:
        raise ValueError("CDSE results require pagination")
    products = {}
    for row in cdse["value"]:
        if not shape(row["GeoFootprint"]).intersects(AREA):
            raise ValueError("Official catalogue result footprint is exterior to query region")
        name = row["Name"].removesuffix(".SAFE")
        products[name] = {"first_utc": row["ContentDate"]["Start"], "last_utc": row["ContentDate"]["End"],
                          "cdse_id": row["Id"], "asf_id": cmr.get(name)}
    return day, {"ASF": cmr_source, "CDSE": cdse_source, "IW_products": products,
                 "ASF_only_products": sorted(cmr.keys() - products.keys()),
                 "CDSE_only_products": sorted(products.keys() - cmr.keys())}


def compare(sessions, dates):
    for row in sessions.values():
        products = dates[row["utc_date"]]["IW_products"]
        gaps = [(max(timestamp(t["first_utc"]) - b, a - timestamp(t["last_utc"]), 0), name)
                for name, t in products.items() for a, b in row["epoch_intervals"]]
        nearest = min(gaps, default=None)
        row["known_intervals"] = [[utc(a), utc(b)] for a, b in row.pop("epoch_intervals")]
        row["nearest_science_product_gap_seconds"] = round(nearest[0], 3) if nearest else None
        row["nearest_science_product"] = nearest[1] if nearest else None
        row["proved_clock_overlap"] = bool(nearest and nearest[0] == 0)
    return {
        "same_day_products": sum(len(d["IW_products"]) for d in dates.values()),
        "days_with_same_day_products": sum(bool(d["IW_products"]) for d in dates.values()),
        "time_overlap_from_public_epoch": sum(x["proved_clock_overlap"] for x in sessions.values()),
        "published_sec_clock_sessions": sum(bool(x["known_intervals"]) for x in sessions.values()),
        "published_sec_clock_sessions_with_same_day_product": sum(
            x["nearest_science_product"] is not None for x in sessions.values()),
        "minimum_gap_s": min((x["nearest_science_product_gap_seconds"] for x in sessions.values()
                              if x["nearest_science_product_gap_seconds"] is not None), default=None),
        "independent_GPS_session_count": sum(x["independent_target_gps_described"] for x in sessions.values()),
        "independent_GPS_days_with_raw_catalogue": sorted({x["utc_date"] for x in sessions.values()
                   if x["independent_target_gps_described"] and dates[x["utc_date"]]["IW_products"]}),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sessions, mit = author_observations()
    days = sorted({r["utc_date"] for r in sessions.values()})
    with ThreadPoolExecutor(max_workers=8) as pool:
        catalog = dict(pool.map(catalogues, days))
    aggregate = compare(sessions, catalog)
    outcome = {"mit": mit, "sessions": sessions, "catalogue_by_utc_day": catalog,
               "aggregate": aggregate, "IW_known_inventory": known_inventory(args.cache),
               "broad_catalogue_query_bbox": list(BOSTON), "reference_scope": STUDY_SITE,
               "raw_OR_ROSbag_science_bytes": 0, "admitted_independent_area_km2": 0}
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(outcome, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps(aggregate, sort_keys=True))


if __name__ == "__main__":
    main()
