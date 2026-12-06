"""Screen official civil digital aerial survey dates against public Sentinel-1 RAW metadata."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import fitz
import requests
from shapely.geometry import Polygon, box, shape


REPORTS = {
    "5273": ("Kriegers Flak II", (38,), 6),
    "7443": ("Kriegers Flak II", (41,), 6),
    "7440": ("Kattegat and Hesselø", (27,), 12),
    "7441": ("Kattegat and Hesselø", (43,), 6),
    "5893": ("Bornholm Energy Island", (16,), 17),
}
BOUNDS = {
    "Kriegers Flak II": (12.28, 54.56, 13.46, 55.56),
    "Kattegat and Hesselø": (10.70, 55.99, 12.38, 56.75),
    "Bornholm Energy Island": (14.0, 54.3, 16.0, 56.05),
}
ASF_API = "https://api.daac.asf.alaska.edu/services/search/param"
CDSE_API = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ASE_DATE = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b")
S1_TIME = re.compile(r"(\d{8}T\d{6})_(\d{8}T\d{6})")
WPT = re.compile(r"WP\s*(\d+)\s*:\s*(\d+\.\d+)°N\s*;\s*(\d+\.\d+)°E")


def fetch(url, limit, params=None):
    for attempt in range(2):
        try:
            with requests.get(url, params=params, stream=True, auth=lambda request: request,
                              headers={"Accept-Encoding": "identity"}, timeout=(10, 25)) as response:
                response.raise_for_status()
                content = response.raw.read(limit + 1, decode_content=True)
                if len(content) > limit:
                    raise ValueError(f"Exceeded bounded response for {url}")
                return content, dict(url=response.url, status=response.status_code, bytes=len(content),
                                     sha256=sha256(content).hexdigest())
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            if attempt == 1:
                raise


def all_reports():
    def report_read(item):
        report_id, (area, pages, count) = item
        payload, evidence = fetch(f"https://ens.dk/media/{report_id}/download", 20_000_000)
        with fitz.open(stream=payload, filetype="pdf") as pdf:
            page_text = "\n".join(pdf[page - 1].get_text() for page in pages)
            dates = [datetime.strptime(day, "%d.%m.%Y").date().isoformat()
                     for day in dict.fromkeys(ASE_DATE.findall(page_text))]
            if len(dates) != count:
                raise ValueError(f"Unexpected {report_id} date count: {dates}")
            if report_id in ("5273", "7440"):
                next_page_text = pdf[pages[-1]].get_text()
                coordinates = {int(index): (float(lon), float(lat))
                               for index, lat, lon in WPT.findall(page_text + next_page_text)}
                expected = {"5273": 26, "7440": 36}[report_id]
                if set(coordinates) != set(range(1, expected + 1)):
                    raise ValueError(f"Incomplete waypoints in {report_id}")
                waypoint_bounds = list(Polygon(list(coordinates.values())).bounds)
            else:
                waypoint_bounds = None
        return dict(report=report_id, area=area, pdf_pages=pages, date_strings=dates,
                    waypoint_bounds=waypoint_bounds, evidence=evidence)

    with ThreadPoolExecutor(max_workers=3) as executor:
        reports = list(executor.map(report_read, REPORTS.items()))
    combined = next(x for x in reports if x["report"] == "7440")
    year2 = next(x for x in reports if x["report"] == "7441")
    if set(year2["date_strings"]) != {x for x in combined["date_strings"] if x.startswith("2024-")}:
        raise ValueError("Joint, consolidated and Year 2 camera dates disagree")
    return reports


def registry(cache):
    catalogue = {key: Polygon(max(record["points"], key=len))
                 for path in sorted(cache.glob("cmr[0-9]*.json"))
                 for key, record in json.loads(path.read_bytes()).items()}
    cdse = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
    added, = [item for item in cdse if item["Name"].endswith("_C426.SAFE")]
    catalogue[added["Name"]] = shape(added["GeoFootprint"])
    if len(catalogue) != 145 or any(not geometry.is_valid for geometry in catalogue.values()):
        raise ValueError("Expected 145 previously verified catalogue parent product geometries")
    return catalogue


def geo_catalogue(api, day, bounds):
    start = day + "T00:00:00Z"
    after_day = (datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat() + "T00:00:00Z"
    end = day + "T23:59:59.999Z"
    polygon = box(*bounds)
    wkt = polygon.wkt
    if api == "asf":
        url = ASF_API
        params = {"platform": "Sentinel-1", "beamMode": "IW", "processingLevel": "RAW", "start": start,
                  "end": end, "intersectsWith": wkt, "output": "geojson", "maxResults": 40}
    else:
        url = CDSE_API
        query = ("Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW__0S') and "
                 f"ContentDate/Start ge {start} and ContentDate/Start lt {after_day} and "
                 f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')")
        params = {"$filter": query, "$select": "Name,ContentDate,GeoFootprint", "$count": "true", "$top": 40}
    body, request = fetch(url, 300_000, params)
    result = json.loads(body)
    if api == "asf":
        features = result["features"]
        rows = [(feature["properties"]["sceneName"], feature["geometry"]) for feature in features]
    else:
        features = result["value"]
        if len(features) != result["@odata.count"] or "@odata.nextLink" in result:
            raise ValueError("Incomplete CDSE catalogue result")
        rows = [(feature["Name"], feature["GeoFootprint"]) for feature in features]
    if len(rows) >= 40:
        raise ValueError("Search hit its fixed result limit")
    matches = []
    for name, geometry in rows:
        match = S1_TIME.search(name)
        if "_IW_RAW__0S" not in name or match is None:
            raise ValueError(f"Unexpected RAW product {name}")
        parsed_time = datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        if day != parsed_time.date().isoformat():
            raise ValueError(f"Unexpected acquisition date {parsed_time}")
        footprint = shape(geometry)
        if not footprint.is_valid or not footprint.intersects(polygon):
            raise ValueError(f"Invalid or non-intersecting footprint {name}")
        coverage = footprint.intersection(polygon).area / polygon.area
        matches.append(dict(name=name.removesuffix(".SAFE"), utc=parsed_time.isoformat(),
                            search_box_overlap_fraction_geographic=round(coverage, 6)))
    return dict(api=api, matches=sorted(matches, key=lambda x: x["name"]), evidence=request)


def run(cache):
    source = registry(cache)
    reports = all_reports()
    events = sorted({(day, item["area"]) for item in reports for day in item["date_strings"]})
    same_day = []
    for day, area in events:
        for name, footprint in source.items():
            match = S1_TIME.search(name)
            parent_day = datetime.strptime(match[1], "%Y%m%dT%H%M%S").date().isoformat()
            if day == parent_day:
                same_day.append(dict(day=day, area=area, product=name,
                                     intersection=footprint.intersects(box(*BOUNDS[area])),
                                     raw_bbox=list(footprint.bounds)))

    def search(event):
        day, area = event
        return dict(day=day, area=area, results=[geo_catalogue(api, day, BOUNDS[area]) for api in ("asf", "cdse")])

    with ThreadPoolExecutor(max_workers=5) as executor:
        catalogue = list(executor.map(search, events))
    ctrl_name, ctrl = next((name, geo) for name, geo in source.items() if name.endswith(("_44A7", "_44A7.SAFE")))
    ctrl_match = S1_TIME.search(ctrl_name)
    ctrl_day = datetime.strptime(ctrl_match[1], "%Y%m%dT%H%M%S").date().isoformat()
    control = [geo_catalogue(api, ctrl_day, ctrl.bounds) for api in ("asf", "cdse")]
    if any(ctrl_name.removesuffix(".SAFE") not in {row["name"] for row in result["matches"]} for result in control):
        raise ValueError("Sentinel-1 catalogue positive control failed")
    return dict(schema=1, parent_count=len(source), reports=reports, search_bounds=BOUNDS,
                distinct_date_area_events=len(events), events_by_area=dict(Counter(area for _, area in events)),
                parent_day_pairs=same_day, official_raw_metadata=catalogue, positive_control=control,
                access=dict(public_frame_exact_time_verified=0, marine_reference_extent_verified=0,
                            scoreable_new_field_count=0, new_independent_whole_field_score=None))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Ordinary metadata-only RFInject inventory cache")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.cache)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    projection = {"events": result["events_by_area"], "parent_date_matches": result["parent_day_pairs"],
                  "archive_product_counts": {api: sum(len(item["results"][index]["matches"])
                                                       for item in result["official_raw_metadata"])
                                             for index, api in enumerate(("asf", "cdse"))}}
    print(json.dumps(projection, ensure_ascii=False))
