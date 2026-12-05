"""Screen two dated civil Trondheim tracking experiments against Sentinel-1 RAW."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree

import requests
from shapely.geometry import Point, Polygon, box, shape


CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
AUTHOR_REPO = "https://raw.githubusercontent.com/Autoferry/sensor_fusion_dataset/main"
MUT_PAPER_XML = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13230884/fullTextXML"
MUT_ARCHIVE = "https://data.archive.sigma2.no/dataset/6723ebbe-2505-4321-b94d-8a4e482cd6bb"
STUDY_BOUNDS = (10.30, 63.41, 10.54, 63.49)
PIRENLON = 10.39908278
PIRENLAT = 63.4389029083
RASTER_AREA = box(*STUDY_BOUNDS)
PROTOCOL = {
    "2021-05-04": (2, 3, 4, 5, 6),
    "2021-05-05": (13, 16, 17, 22),
    "2024-07-17": (),
    "2024-07-19": (),
}


def read_public(url, *, params=None, cap):
    with requests.Session() as session:
        session.auth = lambda request: request  # Avoid local authentication discovery.
        with session.get(url, params=params, timeout=(10, 22), stream=True) as response:
            body = response.raw.read(cap + 1, decode_content=True)
            result = {
                "query": response.url,
                "status": response.status_code,
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
            if response.status_code != 200 or len(body) > cap:
                raise RuntimeError(f"Public read failed or crossed byte cap: {result}")
            return body, result, response.headers.copy()


def iso(epoch):
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def to_epoch(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def approximate_wgs84(north, east):
    # This is only used to check a generous bounding box, not to locate radar targets.
    latitude = PIRENLAT + north / 111_200
    longitude = PIRENLON + east / (111_200 * math.cos(math.radians(PIRENLAT)))
    return Point(longitude, latitude)


def read_ground_truth(number):
    url = f"{AUTHOR_REPO}/scenario{number}/scenario{number}_groundTruth.json"
    body, receipt, _ = read_public(url, cap=700_000)
    frames = json.loads(body)
    epochs = []
    unique_ids = set()
    outside = 0
    for frame in frames:
        for target in frame:
            epoch = float(target["time"])
            north, east = map(float, target["position"][:2])
            if not all(math.isfinite(value) for value in (north, east, epoch)):
                raise ValueError(f"Non-finite reference record in scenario {number}")
            epochs.append(epoch)
            unique_ids.add(target["targetID"])
            outside += not RASTER_AREA.covers(approximate_wgs84(north, east))
    if outside or not epochs:
        raise ValueError(f"Expected truth records within conservative study bounds for scenario {number}")
    summary = {
        "scenario": number,
        "return": receipt,
        "frame_count": len(frames),
        "reference_records": len(epochs),
        "anonymous_distinct_reference_targets": len(unique_ids),
        "outside_conservative_search_area_approx": outside,
        "first_utc": iso(min(epochs)),
        "last_utc": iso(max(epochs)),
        "minimum_pair_gap_seconds": None,
    }
    return summary, epochs


def query_sentinel(date, catalogue):
    first = date + "T00:00:00Z"
    end = date + "T23:59:59.999999Z"
    west, south, east, north = STUDY_BOUNDS
    if catalogue == "ASF":
        params = {
            "provider": "ASF",
            "producer_granule_id": "S1*_IW_RAW*",
            "options[producer_granule_id][pattern]": "true",
            "temporal": f"{first},{end}",
            "bounding_box": ",".join(map(str, STUDY_BOUNDS)),
            "page_size": 24,
        }
        body, receipt, headers = read_public(CMR, params=params, cap=100_000)
        entries = json.loads(body)["feed"]["entry"]
        assert int(headers["CMR-Hits"]) == len(entries), "ASF results paginated"
        products = {}
        for entry in entries:
            if entry["title"].endswith("-RAW"):
                product = entry["title"].removesuffix("-RAW")
                coordinates = [float(value) for value in entry["polygons"][0][0].split()]
                footprint = Polygon(list(zip(coordinates[1::2], coordinates[0::2])))
                products[product] = (entry["id"], entry["time_start"], entry["time_end"], footprint)
    else:
        polygon = f"{west} {south},{east} {south},{east} {north},{west} {north},{west} {south}"
        params = {
            "$filter": "Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') "
                       f"and ContentDate/Start ge {first} and ContentDate/Start le {end} "
                       f"and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({polygon}))')",
            "$select": "Id,Name,ContentDate,GeoFootprint",
            "$top": 24,
        }
        body, receipt, _ = read_public(CDSE, params=params, cap=100_000)
        payload = json.loads(body)
        assert "@odata.nextLink" not in payload, "CDSE results paginated"
        entries = payload["value"]
        products = {
            entry["Name"].removesuffix(".SAFE"):
            (entry["Id"], entry["ContentDate"]["Start"], entry["ContentDate"]["End"], shape(entry["GeoFootprint"]))
            for entry in entries
        }
    footprints = []
    for product, (uid, start, stop, area) in sorted(products.items()):
        footprints.append({
            "product": product,
            "catalogue_uid": uid,
            "start_utc": start,
            "stop_utc": stop,
            "intersects_study_rectangle": area.intersects(RASTER_AREA),
            "covers_study_origin": area.covers(Point(PIRENLON, PIRENLAT)),
        })
    return date, catalogue, receipt | {"total_entries": len(entries), "scientific_products": footprints}


def read_mut_publication():
    body, publication, _ = read_public(MUT_PAPER_XML, cap=250_000)
    article = ElementTree.fromstring(body)
    table, = [table for table in article.iter("table-wrap") if table.findtext("label") == "Table 6"]
    grouped_sequences = {"Single target": [], "Multi target": []}
    inverted_intervals = 0
    for tr in table.iter("tr"):
        values = ["".join(td.itertext()).strip() for td in tr.findall("td")]
        if len(values) < 3:
            continue
        name, start, end = values[:3]
        key, = [label for label in grouped_sequences if name.startswith(label)]
        first, stop = map(time.fromisoformat, (start, end))
        grouped_sequences[key].extend((first, stop))
        inverted_intervals += first > stop
    as_text = " ".join(article.itertext())
    assert "2024-07-17" in as_text and "2024-07-19" in as_text
    assert "synchronize the computer clock to UTC" in as_text
    _, official_archive, _ = read_public(MUT_ARCHIVE, cap=32_000)
    return {
        "primary_paper": publication,
        "archive_landing_page": official_archive,
        "archive_file_bytes_read": 0,
        "sequence_table_inverted_rows": inverted_intervals,
        "printed_clock_table_ranges": {
            label: {"first": min(times).isoformat(), "last": max(times).isoformat(), "sequence_count": len(times) // 2}
            for label, times in grouped_sequences.items()
        },
    }


def audit(cache_path):
    # Use the same 145 already-verified public parents, independently of new catalogue hits.
    parent_count = 0
    area_hits = 0
    files = sorted(cache_path.glob("cmr[0-9]*.json"))
    for source in files:
        for record in json.loads(source.read_bytes()).values():
            region = Polygon(record["points"][0])
            parent_count += 1
            area_hits += region.intersects(RASTER_AREA)
    for entry in json.loads((cache_path / "cdse_20250331T094256.json").read_bytes())["value"]:
        parent_count += 1
        area_hits += shape(entry["GeoFootprint"]).intersects(RASTER_AREA)
    assert parent_count == 145

    scenarios_by_date = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        catalogs = list(pool.map(lambda task: query_sentinel(*task), ((date, provider) for date in PROTOCOL for provider in ("ASF", "CDSE"))))
        readme, author_info, _ = read_public(f"{AUTHOR_REPO}/README.md", cap=18_000)
        assert re.search(rb"4th of May 2021 from 09:44 to 13:41", readme)
        assert re.search(rb"5th of May 2021 from 10:52 to 11:57", readme)
        for date, scenario_ids in PROTOCOL.items():
            scenarios_by_date[date] = list(pool.map(read_ground_truth, scenario_ids))
        mut = read_mut_publication()

    audit_days = {}
    for date, references in scenarios_by_date.items():
        sources = {provider: result for query_date, provider, result in catalogs if query_date == date}
        assert set(entry["product"] for entry in sources["ASF"]["scientific_products"]) == set(
            entry["product"] for entry in sources["CDSE"]["scientific_products"]
        )
        observations = sources["CDSE"]["scientific_products"]
        gap = None
        synced = 0
        for receipt, epochs in references:
            offsets = []
            for product in observations:
                start, stop = to_epoch(product["start_utc"]), to_epoch(product["stop_utc"])
                offsets.extend(max(start - epoch, 0, epoch - stop) for epoch in epochs)
            receipt["minimum_pair_gap_seconds"] = round(min(offsets), 3) if offsets else None
            if offsets:
                synced += offsets.count(0)
                gap = min(offsets) if gap is None else min(gap, min(offsets))
        audit_days[date] = {
            "sources": sources,
            "ground_truth_scenarios": [receipt for receipt, _ in references],
            "minimum_ground_truth_time_to_raw_closest_edge_s": round(gap, 3) if gap is not None else None,
            "synchronous_ground_truth_reference_records": synced,
        }
    return {
        "ordinary_verified_public_raw_parents": parent_count,
        "ordinary_public_raw_parents_geographically_intersecting_trondheim_bounds": area_hits,
        "author_autoferry_readme": author_info,
        "maritime_urban_tracking": mut,
        "target_days": audit_days,
        "new_same_pass_reference_scenes": 0,
        "ship_positions_or_identifiers_retained": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    arguments = parser.parse_args()
    arguments.receipt.write_text(json.dumps(audit(arguments.public_catalogue_cache), indent=2) + "\n", encoding="utf-8")
