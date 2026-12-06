"""Screen a documented civilian aerial vessel survey against public IW RAW discovery."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlparse

from pyproj import Transformer
import requests
from shapely.geometry import Polygon, shape
from shapely.ops import transform, unary_union

FISM = "https://services1.arcgis.com/4TXrdeWh0RyCqPgB/ArcGIS/rest/services/FISM/FeatureServer"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
SURVEY_DAYS = (
    date(2017, 5, 27), date(2017, 6, 10), date(2017, 7, 17),
    date(2017, 7, 30), date(2017, 8, 3), date(2017, 8, 27), date(2017, 9, 29),
)
UTC = timezone.utc
EDT = timezone(timedelta(hours=-4))
AREA = Transformer.from_crs(4326, 5070, always_xy=True).transform
PHOTO_SEQUENCE = re.compile(
    r"(?<![0-9])\d{2}[A-Za-z]{3}\d{2}\s+\d+\.jpg$", re.IGNORECASE
)


def get_json(url, params, cap):
    with requests.get(
        url, params=params, timeout=(8, 25), auth=lambda request: request, stream=True,
    ) as response:
        response.raise_for_status()
        body = response.raw.read(cap + 1, decode_content=True)
        status = response.status_code
    if len(body) > cap:
        raise ValueError(f"Public response exceeded {cap} bytes for {url}")
    doc = json.loads(body)
    if "error" in doc or "errors" in doc:
        raise ValueError(f"Public catalogue returned an error for {url}")
    return doc, {
        "status": status, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
    }


def survey_geometry():
    doc, receipt = get_json(
        f"{FISM}/129/query",
        {"f": "json", "where": "1=1", "outFields": "OID", "outSR": 4326},
        160_000,
    )
    features = doc["features"]
    assert len(features) == 2 and not doc.get("exceededTransferLimit")
    rings = [feature["geometry"]["rings"] for feature in features]
    assert all(len(group) == 1 for group in rings)
    aoi = unary_union([Polygon(group[0]) for group in rings])
    assert aoi.is_valid and aoi.area > 0
    return aoi, {
        "published_aoi_features": len(features),
        "aoi_km2_epsg5070": round(transform(AREA, aoi).area / 1e6, 6),
        "query": receipt,
    }


def survey_vessels():
    layer = f"{FISM}/223"
    schema, schema_receipt = get_json(layer, {"f": "json"}, 24_000)
    count_result, count_receipt = get_json(
        f"{layer}/query", {"f": "json", "where": "1=1", "returnCountOnly": "true"}, 1000,
    )
    expected = count_result["count"]
    assert 0 < expected <= 2000
    pages = []
    records = []
    for offset in range(0, expected, 1000):
        data, receipt = get_json(f"{layer}/query", {
            "f": "json", "where": "1=1", "returnGeometry": "false",
            "outFields": "OBJECTID,Survey_Date,Photo,Boat_ID,Vessel_Class,Vessel_Type,Status",
            "orderByFields": "OBJECTID ASC", "resultOffset": offset, "resultRecordCount": 1000,
        }, 280_000)
        records.extend(feature["attributes"] for feature in data["features"])
        pages.append(receipt)
    assert len(records) == expected == len({row["OBJECTID"] for row in records})
    by_day = defaultdict(list)
    utc_times = Counter()
    for row in records:
        observation = datetime.fromtimestamp(row["Survey_Date"] / 1000, tz=UTC)
        by_day[observation.date()].append(row)
        utc_times[observation.strftime("%H:%M:%S.%f")] += 1
    assert tuple(sorted(by_day)) == SURVEY_DAYS

    return {
        "published_position_rows": expected,
        "day_field_unique_time_components_utc": dict(utc_times),
        "arcgis_field_time_reference": schema["dateFieldsTimeReference"],
        "field_names": [field["name"] for field in schema["fields"]],
        "geometry_requested_for_positions": False,
        "photo_reference_sequence_name_count": sum(
            PHOTO_SEQUENCE.search(row["Photo"] or "") is not None for row in records
        ),
        "rows_with_photo_attachment_capability": expected if schema["hasAttachments"] else 0,
        "days": {day.isoformat(): {
            "position_rows": len(rows),
            "distinct_nonnull_boat_ids": len({r["Boat_ID"] for r in rows if r["Boat_ID"] is not None}),
            "null_boat_id_rows": sum(r["Boat_ID"] is None for r in rows),
            "type_row_counts": dict(Counter(r["Vessel_Type"] for r in rows)),
        } for day, rows in sorted(by_day.items())},
        "receipts": {"schema": schema_receipt, "count": count_receipt, "pages": pages},
    }


def literal(clock):
    return clock.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def local_start(day):
    return datetime.combine(day, time.min, tzinfo=EDT)


def clock(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def catalogue(aoi):
    west, south, east, north = aoi.bounds
    points = [(west, south), (east, south), (east, north), (west, north), (west, south)]
    rectangle = ",".join(f"{lon:.9f} {lat:.9f}" for lon, lat in points)
    start = literal(local_start(SURVEY_DAYS[0]))
    end = literal(local_start(SURVEY_DAYS[-1] + timedelta(days=1)))
    search = (
        "Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW__') and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({rectangle}))') and "
        f"ContentDate/Start lt {end} and ContentDate/End ge {start}"
    )
    doc, receipt = get_json(CDSE, {
        "$select": "Name,Id,GeoFootprint,ContentDate", "$filter": search, "$top": 500,
    }, 120_000)
    assert not doc.get("@odata.nextLink") and len(doc["value"]) < 500
    area = transform(AREA, aoi).area
    overlapping = 0
    same_day = defaultdict(list)
    all_catalogue_names = []
    for product in doc["value"]:
        foot = shape(product["GeoFootprint"])
        assert foot.is_valid
        intersection = transform(AREA, aoi.intersection(foot)).area
        overlapping += intersection > 0
        name = product["Name"]
        all_catalogue_names.append(name)
        t0 = clock(product["ContentDate"]["Start"])
        t1 = clock(product["ContentDate"]["End"])
        for day in SURVEY_DAYS:
            start = local_start(day)
            if t0 < start + timedelta(days=1) and t1 >= start:
                same_day[day.isoformat()].append({
                    "public_catalogue_product": name,
                    "catalogue_uuid": product["Id"],
                    "catalogue_start_utc": literal(t0),
                    "catalogue_end_utc": literal(t1),
                    "catalogue_start_edt": t0.astimezone(EDT).isoformat(),
                    "aoi_overlap_km2_epsg5070": round(intersection / 1e6, 6),
                    "aoi_fraction": round(intersection / area, 6),
                })
    assert len(set(all_catalogue_names)) == len(all_catalogue_names)
    return {
        "season_bbox_catalogue_iw_raw_products": len(all_catalogue_names),
        "season_positive_aoi_geometric_overlap_products": overlapping,
        "same_survey_local_day_catalogue": {
            day.isoformat(): sorted(same_day[day.isoformat()], key=lambda row: row["catalogue_start_utc"])
            for day in SURVEY_DAYS
        },
        "receipt": receipt,
    }


def byte_probe(url):
    with requests.get(
        url, headers={"Range": "bytes=0-31"}, timeout=(8, 20), stream=True,
        allow_redirects=False, auth=lambda request: request,
    ) as response:
        body = response.raw.read(32) if response.status_code == 206 else b""
        redirect = urljoin(url, response.headers["Location"]) if "Location" in response.headers else None
        receipt = {
            "request_host": urlparse(url).hostname,
            "status": response.status_code,
            "redirect_host": urlparse(redirect).hostname if redirect else None,
            "content_range": response.headers.get("Content-Range"),
            "bytes_read": len(body),
            "zip_prefix": body.startswith(b"PK\x03\x04"),
        }
        return receipt, redirect


def archive_probe(url):
    first, redirect = byte_probe(url)
    stages = [first]
    if first["status"] in (301, 302, 303, 307, 308) and redirect:
        target = urlparse(redirect)
        if (target.scheme, target.hostname) == ("https", "sentinel1.asf.alaska.edu"):
            last, _ = byte_probe(redirect)
            stages.append(last)
    return stages


def check_assets(product):
    name = product["public_catalogue_product"].removesuffix(".SAFE")
    doc, receipt = get_json(CMR, {"provider": "ASF", "producer_granule_id": name}, 65_000)
    found = [row for row in doc["feed"]["entry"] if row["title"] == name + "-RAW"]
    links = sorted({
        item["href"] for row in found for item in row.get("links", [])
        if item.get("href", "").startswith("https://")
        and item["href"].endswith("/" + name + ".zip")
        and (urlparse(item["href"]).hostname or "").endswith(".asf.alaska.edu")
    })
    provider_urls = {
        "cdse_odata_archive": f'{CDSE_DOWNLOAD}({product["catalogue_uuid"]})/$value',
        **{f"asf_cmr_archive_{index}": url for index, url in enumerate(links, 1)},
    }
    probes = {}
    for provider, url in provider_urls.items():
        try:
            probes[provider] = archive_probe(url)
        except requests.RequestException as failure:
            probes[provider] = [{"error_type": type(failure).__name__, "bytes_read": 0}]
    return {
        "catalogue_product": name,
        "asf_cmr_exact_raw_matches": len(found),
        "asf_cmr_receipt": receipt,
        "anonymous_range_archive_probes": probes,
        "waveform_decoded": False,
    }


def main(output):
    aoi, geometry = survey_geometry()
    with ThreadPoolExecutor(max_workers=2) as executor:
        vessels_future = executor.submit(survey_vessels)
        catalogue_future = executor.submit(catalogue, aoi)
        vessels = vessels_future.result()
        raw = catalogue_future.result()
    candidates = [product for day in raw["same_survey_local_day_catalogue"].values() for product in day]
    with ThreadPoolExecutor(max_workers=3) as executor:
        archive = list(executor.map(check_assets, candidates))
    result = {
        "survey_geometry": geometry,
        "survey_public_vessel_table": vessels,
        "cdse_raw_discovery": raw,
        "same_day_raw_archive_probes": archive,
        "public_point_acquisition_utc_verified": False,
        "satellite_match_minutes_verified": False,
        "new_eligible_area_km2": 0,
        "new_eligible_capture_dates": 0,
        "source_rows_or_geometries_saved": False,
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("receipt.json"))
    main(parser.parse_args().output)
