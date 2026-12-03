"""Select and anonymously verify repeated opposite-orbit VH GRD assets."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests
from shapely import set_precision
from shapely.geometry import shape
from shapely.ops import transform, unary_union

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "west_opposite_track_history"))
sys.path.insert(0, str(ROOT.parent / "west_prejuly_persistent_sites"))
from availability import catalogue, local_equal_area
from prepare_sources import HOST, item_url, metadata, object_url

START = "2020-06-01T00:00:00Z"
END = "2020-07-18T23:59:59Z"
TARGET_FRACTION = 0.999
MAX_PRODUCTS = 180
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def placed(geometry, project):
    return set_precision(transform(project, geometry), 1.0)


def proportion(geometry, parent):
    area = geometry.area / parent.area
    if area > 1.00001:
        raise ValueError("Coverage exceeds the parent area")
    return round(min(area, 1.0), 6)


def selected_history(parent):
    reference_url = item_url(parent)
    item = metadata(reference_url)
    props = item["properties"]
    if props["s1:product_identifier"] != parent or props["sat:orbit_state"] != "descending":
        raise ValueError("Reference product identity mismatch")
    footprint = shape(item["geometry"])
    project = local_equal_area(footprint)
    parent_area = placed(footprint, project)
    records, response_bytes = catalogue(
        {
            "platform": "SA,SB", "flightDirection": "ASCENDING", "beamMode": "IW",
            "processingLevel": "GRD_HD", "start": START, "end": END,
            "maxResults": MAX_PRODUCTS, "intersectsWith": footprint.wkt,
        }
    )
    if len(records) >= MAX_PRODUCTS:
        raise ValueError("Historical catalogue may have reached its result limit")
    by_track = defaultdict(lambda: defaultdict(dict))
    for record in records:
        prop = record["properties"]
        if prop["polarization"] != "VV+VH" or prop["flightDirection"] != "ASCENDING":
            continue
        overlap = placed(shape(record["geometry"]), project).intersection(parent_area)
        if overlap.area > 0:
            day = prop["startTime"][:10].replace("-", "")
            by_track[int(prop["pathNumber"])][day][prop["sceneName"]] = overlap

    available = []
    for track, overpasses in by_track.items():
        dates = sorted(overpasses, reverse=True)[:2]
        if len(dates) < 2:
            continue
        day_geometries = [unary_union(list(overpasses[day].values())) for day in dates]
        repeated = day_geometries[0].intersection(day_geometries[1])
        groups = [
            {
                "date": day,
                "relative_orbit": track,
                "nominal_parent_coverage": proportion(day_geometry, parent_area),
                "products": sorted(overpasses[day]),
            }
            for day, day_geometry in zip(dates, day_geometries)
        ]
        available.append((track, repeated, groups))

    groups, used_tracks = [], []
    covered = unary_union([])
    while available and proportion(covered, parent_area) < TARGET_FRACTION:
        best = max(
            range(len(available)),
            key=lambda i: (available[i][1].difference(covered).area, -available[i][0]),
        )
        track, repeated, dates = available.pop(best)
        if repeated.difference(covered).area <= 0:
            break
        groups.extend(dates)
        used_tracks.append(track)
        covered = covered.union(repeated)

    return {
        "parent": parent,
        "parent_stac": reference_url,
        "parent_direction": "DESCENDING",
        "parent_relative_orbit": props["sat:relative_orbit"],
        "parent_acquisition_start_utc": props["start_datetime"],
        "parent_acquisition_end_utc": props["end_datetime"],
        "asf_response_bytes": response_bytes,
        "selected_relative_orbits": used_tracks,
        "nominal_same_track_repeat_coverage": proportion(covered, parent_area),
        "groups": sorted(groups, key=lambda group: (group["relative_orbit"], group["date"])),
    }


def https_asset(item, key):
    asset = urlsplit(item["assets"][key]["href"])
    if asset.scheme != "s3" or asset.netloc != "sentinel-s1-l1c" or asset.query:
        raise ValueError("Asset is outside the public S3 mirror")
    return "https://" + HOST + asset.path


def get_prefix(url, count):
    with requests.Session() as session:
        session.trust_env = False
        headers = {"Range": f"bytes=0-{count - 1}", "Accept-Encoding": "identity"}
        with session.get(url, headers=headers, stream=True, timeout=(6, 12)) as response:
            expected = f"bytes 0-{count - 1}/"
            content_range = response.headers.get("Content-Range", "")
            if response.status_code != 206 or not content_range.startswith(expected):
                raise ValueError(f"Expected bounded range for {url}: {response.status_code}")
            raw = response.raw.read(count)
    if len(raw) != count:
        raise ValueError(f"Truncated range for {url}")
    return raw, int(content_range.removeprefix(expected))


def validate(product):
    url = item_url(product)
    item = metadata(url)
    properties = item["properties"]
    actual = properties["s1:product_identifier"]
    if actual.rsplit("_", 1)[0] != product.rsplit("_", 1)[0]:
        raise ValueError("ASF and Earth Search sensing identities disagree")
    if properties["sat:orbit_state"] != "ascending":
        raise ValueError("Expected ascending product")
    if properties["sar:instrument_mode"] != "IW" or properties["sar:product_type"] != "GRD":
        raise ValueError("Expected IW GRD")
    start, end = properties["start_datetime"], properties["end_datetime"]
    start_time = datetime.fromisoformat(start.replace("Z", "+00:00"))
    if not (START[:10] <= start[:10] <= END[:10]):
        raise ValueError("Acquisition lies outside the prespecified cutoff")
    measurement = object_url(item, "vh")
    annotation = https_asset(item, "schema-product-vh")
    gain = https_asset(item, "schema-calibration-vh")
    noise = https_asset(item, "schema-noise-vh")
    if not all(f"/{actual}/" in asset for asset in (measurement, annotation, gain, noise)):
        raise ValueError("S3 asset does not share the Earth Search product identifier")
    tiff_prefix, tiff_size = get_prefix(measurement, 16)
    if not tiff_prefix.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):
        raise ValueError("Measurement prefix is not TIFF")
    xml_prefix, xml_size = get_prefix(annotation, 1024)
    matched = re.search(rb"<adsHeader>.*?</adsHeader>", xml_prefix, re.DOTALL)
    if matched is None:
        raise ValueError("Annotation header is absent from the bounded prefix")
    header = ElementTree.fromstring(matched.group())
    identity_fields = {
        "missionId": actual[:3], "mode": "IW", "polarisation": "VH",
        "productType": "GRD", "absoluteOrbitNumber": str(properties["sat:absolute_orbit"]),
        "missionDataTakeId": str(properties["s1:datatake_id"]),
        "startTime": start.removesuffix("Z"), "stopTime": end.removesuffix("Z"),
    }
    for key, expected in identity_fields.items():
        if header.findtext(key) != expected:
            raise ValueError(f"Annotation and Earth Search {key} disagree")
    checks = {"measurement": tiff_size, "annotation": xml_size}
    for key, asset in (("calibration", gain), ("noise", noise)):
        prefix, size = get_prefix(asset, 16)
        if not prefix.startswith((b"<?xml", b"<")):
            raise ValueError(f"The {key} prefix is not XML")
        checks[key] = size
    return {
        "product": actual,
        "asf_product": product,
        "stac_item": url,
        "date": start_time.strftime("%Y%m%d"),
        "relative_orbit": properties["sat:relative_orbit"],
        "absolute_orbit": properties["sat:absolute_orbit"],
        "flight_direction": "ASCENDING",
        "sensing_start_utc": start,
        "sensing_end_utc": end,
        "processing_utc": properties.get("s1:processing_datetime"),
        "datatake_id": properties["s1:datatake_id"],
        "slice_number": properties["s1:slice_number"],
        "measurement": measurement,
        "annotation": annotation,
        "calibration": gain,
        "noise": noise,
        "object_bytes": checks,
        "anonymous_range_status": 206,
        "range_transfer_bytes": 1072,
    }


def copernicus_times(assets):
    selected_names = {asset["product"] + ".SAFE": asset for asset in assets}
    names = " or ".join(f"Name eq '{name}'" for name in selected_names)
    params = {
        "$filter": f"Collection/Name eq 'SENTINEL-1' and ({names})",
        "$select": "Name,ContentDate",
        "$top": len(assets) * 3,
    }
    with requests.get(CDSE, params=params, stream=True, timeout=(8, 14)) as response:
        response.raise_for_status()
        raw = response.raw.read(65_537, decode_content=True)
    if len(raw) > 65_536:
        raise ValueError("Copernicus metadata batch exceeds 64 KiB")
    receipt = json.loads(raw)
    records = receipt["value"]
    if "@odata.nextLink" in receipt or {row["Name"] for row in records} != selected_names.keys():
        raise ValueError("Copernicus catalogue did not provide every exact product")
    if len(records) != len(assets):
        raise ValueError("Copernicus catalogue returned duplicate exact products")
    for row in records:
        asset = selected_names[row["Name"]]
        official = row["ContentDate"]
        for comparison, key in (
            ("Start", "sensing_start_utc"),
            ("End", "sensing_end_utc"),
        ):
            full = datetime.fromisoformat(asset[key].replace("Z", "+00:00"))
            published = datetime.fromisoformat(official[comparison].replace("Z", "+00:00"))
            delta_us = round((published - full).total_seconds() * 1_000_000)
            if not -999 <= delta_us <= 0:
                raise ValueError("Copernicus timestamp disagrees beyond millisecond truncation")
        asset["cdse_sensing_start_utc"] = official["Start"]
        asset["cdse_sensing_end_utc"] = official["End"]
    return len(raw)


def main():
    occurrences = ROOT.parent / "west_grd_novelty" / "sources.json"
    references = json.loads(occurrences.read_text(encoding="utf-8"))
    parent_products = {
        day: value["groups"][-1][0]["product"] for day, value in references.items()
    }
    with ThreadPoolExecutor(max_workers=8) as workers:
        cases = dict(zip(parent_products, workers.map(selected_history, parent_products.values())))
        products = sorted({
            product for case in cases.values()
            for group in case["groups"] for product in group["products"]
        })
        assets = dict(zip(products, workers.map(validate, products)))
        values = list(assets.values())
        batches = [values[i : i + 5] for i in range(0, len(values), 5)]
        cdse_bytes = sum(workers.map(copernicus_times, batches))
    for case in cases.values():
        for group in case["groups"]:
            if any(
                assets[p]["date"] != group["date"]
                or assets[p]["relative_orbit"] != group["relative_orbit"]
                for p in group["products"]
            ):
                raise ValueError("ASF and range-verified selection groups disagree")
    result = {
        "asf_metadata_interval_utc": [START, END],
        "target_nominal_same_track_two_date_coverage": TARGET_FRACTION,
        "raster_samples_read": False,
        "any_labels_read": False,
        "asset_prefix_bytes": sum(asset["range_transfer_bytes"] for asset in assets.values()),
        "cdse_metadata_response_bytes_decoded": cdse_bytes,
        "cdse_clock_semantics": "ContentDate fields truncate native XML precision to milliseconds",
        "cases": cases,
        "assets": assets,
    }
    (ROOT / "assets.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
