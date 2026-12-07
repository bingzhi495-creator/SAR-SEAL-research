"""Bounded anonymous catalogue and ZIP-prefix checks for two JRC examples."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests
from pyproj import Geod
from shapely.geometry import shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union


CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
JRC_TREE = "https://api.github.com/repos/ec-europa/sumo/git/trees/1a0a151d31ac048f568ac6e01ad937042eee581d"
RFINJECT = "https://huggingface.co/datasets/RFInject/v1/resolve/main/RFInject.csv"
JRC_REPORT = "https://publications.jrc.ec.europa.eu/repository/handle/JRC92666"
PAPER = "https://www.mdpi.com/2072-4292/9/3/246"
CASES = (
    ("S1A_IW_GRDH_1SDV_20160704T175421_20160704T175446_012002_012865_965A", "2016-07-04T17:52:00Z", "2016-07-04T17:57:00Z"),
    ("S1A_IW_GRDH_1SDV_20141016T173306_20141016T173335_002858_0033AF_FA6D", "2014-10-16T17:31:00Z", "2014-10-16T17:36:00Z"),
)
GEOD = Geod(ellps="WGS84")


def get(url, limit, params=None, headers=None, take_prefix=False):
    with requests.get(url, params=params, headers=headers, stream=True, timeout=(12, 30)) as response:
        response.raw.decode_content = True
        amount = limit if take_prefix else limit + 1
        payload = response.raw.read(amount)
        if len(payload) > limit:
            raise ValueError(f"Response exceeded limit at {url}")
        metadata = {
            "http": response.status_code,
            "bytes_consumed": len(payload),
            "range": response.headers.get("Content-Range"),
            "mime": response.headers.get("Content-Type"),
        }
        return metadata, payload, response.headers.get("CMR-Hits")


def checked_json(url, limit, params=None):
    info, body, cmr_hits = get(url, limit, params)
    if info["http"] != 200:
        raise RuntimeError(f"Unexpected catalogue status {url}: {info['http']}")
    return info, json.loads(body), cmr_hits


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def overlap(a, b):
    start = max(utc(a["Start"]), utc(b["Start"]))
    end = min(utc(a["End"]), utc(b["End"]))
    return max(0.0, (end - start).total_seconds())


def area(geometry):
    if geometry.geom_type == "Polygon":
        return abs(GEOD.geometry_area_perimeter(orient(geometry))[0])
    if hasattr(geometry, "geoms"):
        return sum(area(part) for part in geometry.geoms)
    return 0.0


def zip_prefix(url):
    result, body, _ = get(url, 32, headers={"Range": "bytes=0-31", "Accept-Encoding": "identity"}, take_prefix=True)
    result["url"] = url
    result["zip_local_header"] = body.startswith(b"PK\x03\x04")
    return result


def case_check(case):
    parent, start, stop = case
    orbit, take, parent_suffix = parent.split("_")[-3:]
    cdse_filter = (
        "Collection/Name eq 'SENTINEL-1' "
        f"and ContentDate/Start ge {start} and ContentDate/Start le {stop} "
        f"and contains(Name,'_{take}_')"
    )
    cdse_info, cdse, _ = checked_json(CDSE, 240_000, {
        "$filter": cdse_filter, "$select": "Name,Id,ContentDate,GeoFootprint", "$top": 100,
    })
    if cdse.get("@odata.nextLink"):
        raise RuntimeError("Unexpected CDSE pagination")
    rows = cdse["value"]
    focused = [row for row in rows if row["Name"].removesuffix(".SAFE") == parent]
    if len(focused) != 1:
        raise RuntimeError(f"Expected exactly one JRC parent, got {len(focused)}")
    focused = focused[0]
    footprint = shape(focused["GeoFootprint"])
    scene_duration = (utc(focused["ContentDate"]["End"]) - utc(focused["ContentDate"]["Start"])).total_seconds()
    cdse_raw = []
    clipped_footprints = []
    for row in rows:
        if not row["Name"].startswith("S1A_IW_RAW__0SDV_") or f"_{orbit}_{take}_" not in row["Name"]:
            continue
        seconds = overlap(focused["ContentDate"], row["ContentDate"])
        if seconds:
            nominal_fraction = None
            if row.get("GeoFootprint"):
                coverage = footprint.intersection(shape(row["GeoFootprint"]))
                nominal_fraction = area(coverage) / area(footprint)
                clipped_footprints.append(coverage)
            cdse_raw.append({
                "product": row["Name"], "id": row["Id"], "clock_utc": row["ContentDate"],
                "interval_overlap_s": seconds, "interval_fraction": seconds / scene_duration,
                "focused_nominal_geometry_overlap_fraction": nominal_fraction,
            })
    cdse_raw.sort(key=lambda row: row["clock_utc"]["Start"])

    cmr_search = f"S1A_IW_RAW__0SDV_*_{orbit}_{take}_*"
    cmr_info, cmr, hits = checked_json(CMR, 250_000, {
        "provider": "ASF", "granule_ur": cmr_search,
        "options[granule_ur][pattern]": "true", "page_size": 100,
    })
    if int(hits) != len(cmr["items"]):
        raise RuntimeError("Unexpected ASF pagination")
    cmr_overlaps = []
    cmr_downloads = []
    cdse_names = {row["product"].removesuffix(".SAFE") for row in cdse_raw}
    cmr_types = Counter()
    for row in cmr["items"]:
        umm = row["umm"]
        name = umm["GranuleUR"]
        cmr_types[row["meta"]["collection-concept-id"]] += 1
        interval = umm["TemporalExtent"]["RangeDateTime"]
        cmr_clock = {"Start": interval["BeginningDateTime"], "End": interval["EndingDateTime"]}
        if overlap(focused["ContentDate"], cmr_clock):
            cmr_overlaps.append(name)
        raw_name = name.removesuffix("-RAW")
        if name.endswith("-RAW") and raw_name in cdse_names:
            for raw_url in umm.get("RelatedUrls", []):
                link = raw_url["URL"]
                split = urlsplit(link)
                if split.scheme == "https" and split.netloc == "datapool.asf.alaska.edu" and split.path.endswith(f"/{raw_name}.zip"):
                    cmr_downloads.append(link)
    urls = [
        f"https://{host}.dataspace.copernicus.eu/odata/v1/Products({row['id']})/$value"
        for row in cdse_raw for host in ("download", "zipper")
    ]
    urls.extend(sorted(set(cmr_downloads)))
    with ThreadPoolExecutor(max_workers=7) as pool:
        archive_checks = list(pool.map(zip_prefix, urls))
    return {
        "focused_product": parent,
        "suffix": parent_suffix,
        "focused_id": focused["Id"],
        "focused_clock_utc": focused["ContentDate"],
        "focused_duration_s": scene_duration,
        "focused_nominal_footprint_km2": round(area(footprint) / 1e6, 3),
        "overlapping_raw_union_fraction_of_focused_nominal_geometry": area(unary_union(clipped_footprints)) / area(footprint),
        "cdse_query": {**cdse_info, "filter": cdse_filter, "returned_records": len(rows)},
        "cdse_overlapping_raw": cdse_raw,
        "asf_query": {**cmr_info, "granule_pattern": cmr_search, "returned_records": int(hits), "count_by_collection": dict(sorted(cmr_types.items()))},
        "asf_overlapping_granule_urs": sorted(cmr_overlaps),
        "archive_checks_0_31": archive_checks,
    }


def repository_check():
    info, tree, _ = checked_json(JRC_TREE, 600_000, {"recursive": 1})
    if tree["truncated"]:
        raise RuntimeError("JRC tree incomplete")
    paths = sorted(row["path"] for row in tree["tree"] if row["type"] == "blob")
    return {
        **info,
        "url": JRC_TREE,
        "blob_files": len(paths),
        "exact_suffix_or_take_file_matches": [path for path in paths if any(code in path.upper() for code in ("965A", "FA6D", "012865", "0033AF"))],
        "geojson_shp_csv_files": [path for path in paths if path.lower().endswith((".geojson", ".shp", ".csv"))],
    }


def rfinject_check():
    info, body, _ = get(RFINJECT, 650_000)
    if info["http"] != 200:
        raise RuntimeError("Unexpected RFInject CSV status")
    names = {row["Name"].upper() for row in csv.DictReader(StringIO(body.decode("utf-8-sig")))}
    return {
        **info,
        "url": RFINJECT,
        "distinct_mother_products": len(names),
        "date_matches": {date: sum(date in name for name in names) for date in ("20160704", "20141016")},
        "same_orbit_datatake_matches": {key: sum(key in name for name in names) for key in ("012002_012865", "002858_0033AF")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=5) as pool:
        checks = [pool.submit(case_check, case) for case in CASES]
        repository = pool.submit(repository_check)
        rfinject = pool.submit(rfinject_check)
        report = pool.submit(get, JRC_REPORT, 150_000)
    result = {
        "jrc_paper": PAPER,
        "jrc_report_landing": {**report.result()[0], "url": JRC_REPORT},
        "jrc_source_repository": repository.result(),
        "rfinject_mothers": rfinject.result(),
        "cases": [check.result() for check in checks],
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
