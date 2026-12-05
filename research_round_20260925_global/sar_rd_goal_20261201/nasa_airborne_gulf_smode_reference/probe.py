#!/usr/bin/env python3
"""Bounded anonymous reference check of two civil NASA aircraft campaigns."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
import re
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

from PIL import Image
from pyproj import Transformer
import requests
from requests.adapters import HTTPAdapter
from shapely.geometry import Polygon, box
from shapely.ops import transform
from urllib3.util.retry import Retry

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
GULF_OPTICAL = "https://aviris.jpl.nasa.gov/arcgis/AVIRIS_2010.kml"
GULF_RADAR = "C4261555796-ASF"
DOPPLER = "C2301076107-POCLOUD"
VISIBLE = "C2431654574-POCLOUD"
GULF_REGION = (-95, 27, -85, 31)
GULF_WINDOW = "2010-06-20T00:00:00Z,2010-06-26T00:00:00Z"
PILOT_WINDOW = "2021-10-22T19:03:00Z,2021-10-22T20:05:00Z"


def read(url, *, params=None, limit=200000, range_probe=False):
    headers = {"Accept-Encoding": "identity"}
    if range_probe:
        headers["Range"] = "bytes=0-4095"
        limit = 4096
    with requests.Session() as session:
        session.auth = lambda request: request
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=1, connect=1)))
        with session.get(url, params=params, headers=headers, allow_redirects=False,
                         stream=True, timeout=(10, 16)) as response:
            receipt = {"source": response.url, "status": response.status_code,
                       "http_date": response.headers.get("Date")}
            if range_probe and response.status_code in (301, 302, 303, 307, 308, 401, 403):
                loc = urlsplit(response.headers.get("Location", ""))
                receipt.update({"bytes_read": 0, "redirect_host": loc.hostname,
                                "redirect_path": loc.path, "redirect_followed": False})
                return b"", receipt
            response.raise_for_status()
            body = response.raw.read(limit if range_probe else limit + 1, decode_content=True)
            if len(body) > limit:
                raise ValueError("Input exceeded the declared response ceiling")
            receipt.update({"bytes_read": len(body), "sha256": sha256(body).hexdigest()})
            if range_probe:
                receipt["content_range"] = response.headers.get("Content-Range")
            return body, receipt


def query(concept, time, *, bbox_coordinates=None, count=60, limit=1000000):
    params = {"collection_concept_id": concept, "temporal": time, "page_size": count}
    if bbox_coordinates is not None:
        params["bounding_box"] = ",".join(map(str, bbox_coordinates))
    raw, source = read(CMR, params=params, limit=limit)
    return json.loads(raw), source


def timestamp(text_value):
    return datetime.fromisoformat(text_value.replace("Z", "+00:00"))


def bound(umm):
    roll = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["BoundingRectangles"][0]
    return tuple(roll[x + "BoundingCoordinate"] for x in ("West", "South", "East", "North"))


def as_polygon(umm):
    rolled = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    return Polygon([(pt["Longitude"], pt["Latitude"])
                    for pt in rolled[0]["Boundary"]["Points"]]).buffer(0)


def radar_interval(umm):
    v = umm["TemporalExtent"]["RangeDateTime"]
    return v["BeginningDateTime"], v["EndingDateTime"]


def archive_optical():
    b, source = read(GULF_OPTICAL, limit=1200000)
    kml = ET.fromstring(b)
    placemarks = kml.findall(".//{*}Placemark")
    transform_to_utm = Transformer.from_crs(4326, 32616, always_xy=True).transform
    region = box(*GULF_REGION)
    region_rows = []
    overflow = 0
    timed = 0
    for entry in placemarks:
        coord = entry.findtext(".//{*}Polygon/{*}outerBoundaryIs/{*}LinearRing/{*}coordinates")
        desc = entry.findtext("{*}description") or ""
        match = re.search(r"(\d{1,2}/\d{1,2}/2010)\s+UTC\s+(\d{1,2}:\d{2}(?::\d{2})?)", desc)
        if not coord or not match:
            continue
        fields = list(map(int, match[2].split(":")))
        fields.extend([0] * (3 - len(fields)))
        hours, minutes, seconds = fields
        if hours > 23 or minutes > 60 or seconds > 59:
            raise ValueError("Unexpected time encoding in the published KML")
        overflow += minutes == 60
        timed += 1
        acquisition = datetime.strptime(match[1], "%m/%d/%Y").replace(tzinfo=timezone.utc)
        acquisition += timedelta(hours=hours, minutes=minutes, seconds=seconds)
        shape = Polygon([tuple(map(float, triplet.split(",")[:2]))
                         for triplet in coord.split()]).buffer(0)
        if shape.intersects(region):
            region_rows.append((acquisition, entry.findtext("{*}name"),
                                transform(transform_to_utm, shape)))
    return region_rows, {"kml": source, "all_placemarks": len(placemarks),
                         "timed_geometries": timed, "display_minute_60_rolled_to_next_hour": overflow,
                         "gulf_geometries": len(region_rows),
                         "gulf_product_dates": dict(sorted(Counter(
                             d.date().isoformat() for d, _, _ in region_rows).items()))}


def public_http_data(umm, host, *, extension=None):
    for item in umm.get("RelatedUrls", []):
        url = item.get("URL", "")
        parsed = urlsplit(url)
        if (parsed.scheme == "https" and parsed.hostname == host and not parsed.username
                and not parsed.password and not parsed.query and item.get("Type") == "GET DATA"
                and (extension is None or parsed.path.endswith(extension))):
            return url
    raise ValueError("No precise official authorized route announced for the selected object")


def gulf():
    with ThreadPoolExecutor(max_workers=2) as pool:
        optical_job = pool.submit(archive_optical)
        radar, rad_source = query(GULF_RADAR, GULF_WINDOW, bbox_coordinates=GULF_REGION)
        optical, op_source = optical_job.result()
    if radar["hits"] != len(radar["items"]):
        raise ValueError("UAVSAR metadata query was not complete for its declared scope")
    to_utm = Transformer.from_crs(4326, 32616, always_xy=True).transform
    product_pairs = []
    unique = set()
    schemes = Counter()
    acquisition_groups = set()
    dates = Counter()
    for item in radar["items"]:
        u = item["umm"]
        start = timestamp(radar_interval(u)[0])
        group = "_".join(u["GranuleUR"].split("_")[:5])
        acquisition_groups.add(group)
        dates[start.date().isoformat()] += 1
        for link in u.get("RelatedUrls", []):
            href = urlsplit(link.get("URL", ""))
            suffix = href.path.rpartition(".")[-1]
            if link.get("Type") == "GET DATA" and href.scheme == "https":
                schemes[suffix] += 1
        region = transform(to_utm, as_polygon(u))
        for av_start, name, av_polygon in optical:
            km2 = region.intersection(av_polygon).area / 1e6
            if km2 > 0:
                unique.add((group, name))
                separation = abs((start - av_start).total_seconds())
                product_pairs.append((separation, km2, u["GranuleUR"], name, start, av_start, u))
    if not product_pairs:
        raise ValueError("The expected geometric positive control is absent")
    selected = min(product_pairs, key=lambda item: (item[0], -item[1], item[2], item[3]))
    elapsed, square_km, radar_name, av_name, radar_time, optics_time, metadata = selected
    _, transport = read(public_http_data(metadata, "cumulus.asf.earthdatacloud.nasa.gov",
                                        extension=".mlc"), range_probe=True)
    public_page = "https://uavsar.jpl.nasa.gov/cgi-bin/product.pl"
    b, page_receipt = read(public_page, params={"jobName": radar_name}, limit=40000)
    page_receipt["slc_documented_in_page"] = b"Single Look Complex (SLC)" in b
    jpeg = f"https://aviris.jpl.nasa.gov/aviris_locator/y10_RGB/{av_name}_sc01_RGB.jpeg"
    public_preview, av_receipt = read(jpeg, range_probe=True)
    with Image.open(BytesIO(public_preview)) as readable:
        av_receipt["inspection"] = "JPEG header and dimensions from public preview prefix"
        av_receipt["preview_dimensions_px"] = list(readable.size)
        av_receipt["format"] = readable.format
    return {"radar": {"catalogue": rad_source, "products": radar["hits"], "by_date": dates,
                      "unique_flight_take_prefixes": len(acquisition_groups),
                      "official_get_data_suffixes": schemes},
            "optical": op_source, "nominal_geometry_product_pair_count": len(product_pairs),
            "nominal_geometry_flight_take_pair_count": len(unique),
            "same_utc_date_pairs": sum(row[4].date() == row[5].date() for row in product_pairs),
            "pairs_within_60_seconds": sum(row[0] <= 60 for row in product_pairs),
            "closest_nominal_overlap": {"radar_product": radar_name, "optical_flight_line": av_name,
                                        "radar_time_utc": radar_time.isoformat(),
                                        "aviris_time_utc": optics_time.isoformat(),
                                        "nominal_area_km2": round(square_km, 5),
                                        "radar_vs_optical_seconds": elapsed,
                                        "public_radar_landing": page_receipt,
                                        "radar_product_format": "UAVSAR PolSAR MLC",
                                        "radar_numeric_probe": transport, "optical_quicklook": av_receipt}}


def pilot():
    radiometry, source = query(DOPPLER, PILOT_WINDOW, count=200, limit=500000)
    if radiometry["hits"] != len(radiometry["items"]):
        raise ValueError("Incomplete S-MODE radar block input")

    def key(item):
        return (radar_interval(item["umm"])[0], item["umm"]["GranuleUR"])

    all_rows = sorted(radiometry["items"], key=key)
    sampled = all_rows[::12]

    def do_probe(entry):
        r = entry["umm"]
        interval = radar_interval(r)
        optical, optical_receipt = query(VISIBLE, ",".join(interval), bbox_coordinates=bound(r),
                                         count=5, limit=30000)
        result = {"radar": r["GranuleUR"], "radar_concept_id": entry["meta"]["concept-id"],
                  "radar_metadata_interval_utc": list(interval), "frame_metadata_hits": optical["hits"],
                  "camera_catalogue_request": optical_receipt}
        if optical["hits"]:
            radar_url = public_http_data(r, "archive.podaac.earthdata.nasa.gov", extension=".nc")
            first = optical["items"][0]
            visible = first["umm"]
            opt_url = public_http_data(visible, "archive.podaac.earthdata.nasa.gov", extension=".tif")
            _, radar_check = read(radar_url, range_probe=True)
            _, optical_check = read(opt_url, range_probe=True)
            radar_box = box(*bound(r))
            result.update({"radar_data": radar_check, "one_camera_frame_data": optical_check,
                           "one_camera_frame_concept_id": first["meta"]["concept-id"],
                           "one_camera_frame_metadata_utc": radar_interval(visible)[0],
                           "first_page_camera_rectangles_intersect": sum(
                               radar_box.intersects(box(*bound(frame["umm"])))
                               for frame in optical["items"])})
        return result

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(do_probe, sampled))
    return {"radar_catalogue": source, "radar_results_before_sampling": len(all_rows),
            "one_catalogue_window_every_radar_records": 12,
            "radar_windows_sampled": len(sampled), "windows_with_camera_bounding_overlap": sum(
                result["frame_metadata_hits"] > 0 for result in results),
            "total_frame_metadata_hits_across_disjoint_windows": sum(
                result["frame_metadata_hits"] for result in results),
            "windows": results}


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:
        gulf_job, pilot_job = pool.submit(gulf), pool.submit(pilot)
        result = {"gulf_uavsar_aviris": gulf_job.result(), "smode_dopplerscatt_mass": pilot_job.result()}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


