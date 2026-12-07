"""Check public Ravenna S1C L0 discovery, exact IW1 geometry and anonymous asset routes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shapely.geometry import Point, Polygon

CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CREO = "https://datahub.creodias.eu/odata/v1/Products"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
EODC = "https://catalogue.services.eodc.eu/collections/S1_RAW/items/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
MNSW = "https://www.mnsw.gov.it/arrivals_departures-api/v1/"
NAMES = {
    "D584": "S1C_IW_RAW__0SDV_20261205T165740_20261205T165812_010642_015480_D584",
    "2BBA": "S1C_IW_RAW__0SDV_20261205T165715_20261205T165747_010642_015480_2BBA",
}
BURST_QUERY = {
    "collection_concept_id": "C2709161906-ASF",
    "temporal": "2026-12-05T16:57:12Z,2026-12-05T16:58:14Z",
    "bounding_box": "12.25,44.46,12.42,44.55",
    "page_size": 25,
}
FIXED_POINTS = {
    "cruise_terminal_proxy": [12.28517, 44.49581],
    "harbour_entrance_proxy": [12.306, 44.4948],
}
PREFIX = 256
CAP = 192 * 1024


def read(url, params=None, prefix=False, language=None):
    headers = {"Accept-Encoding": "identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{PREFIX-1}"
    if language:
        headers["Accept-Language"] = language
    with requests.Session() as session:
        session.trust_env = True
        # Even with a transport proxy configured, never use the user's netrc.
        session.auth = lambda request: request
        with session.get(url, params=params, timeout=(6, 15), stream=True,
                         headers=headers, allow_redirects=False) as response:
            data = response.raw.read(PREFIX if prefix else CAP + 1, decode_content=True)
            if not prefix and len(data) > CAP:
                raise ValueError("Response exceeded pre-set cap")
            meta = {"url": response.url, "status": response.status_code,
                    "body_bytes": len(data), "sha256": sha256(data).hexdigest(),
                    "content_type": response.headers.get("Content-Type"),
                    "content_range": response.headers.get("Content-Range")}
            if prefix:
                meta["requested_range"] = headers["Range"]
            location = response.headers.get("Location")
            if location:
                parsed = urlsplit(location)
                meta["redirect_host"] = parsed.hostname
                meta["redirect_path"] = parsed.path
            return response, data, meta


def catalogue(base_url, name):
    _, data, meta = read(base_url, {"$filter": f"Name eq '{name}.SAFE'",
                                   "$expand": "Locations", "$top": 2})
    product, = json.loads(data)["value"]
    assert product["Name"] == name + ".SAFE"
    return product, meta


def burst_detail(item):
    umm = item["umm"]
    geometry = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    polygons = [Polygon([(pt["Longitude"], pt["Latitude"])
                         for pt in row["Boundary"]["Points"]]) for row in geometry]
    return {
        "id": item["meta"]["concept-id"], "name": umm["GranuleUR"],
        **umm["TemporalExtent"]["RangeDateTime"],
        "fixed_points": {key: any(poly.covers(Point(point)) for poly in polygons)
                         for key, point in FIXED_POINTS.items()},
    }


def run_product(name):
    public, cdse = catalogue(CDSE, name)
    cloud, creo = catalogue(CREO, name)
    assert cloud["Id"] == public["Id"] and cloud["S3Path"] == public["S3Path"]
    pid = public["Id"]
    raw_url = f"{DOWNLOAD}({pid})"
    _, node_data, node_record = read(f"{raw_url}/Nodes({name}.SAFE)/Nodes")
    nodes = json.loads(node_data)["result"]
    signals = {pol: next(node for node in nodes if f"-raw-s-{pol.lower()}-" in node["Name"]
                         and node["Name"].endswith("-015480.dat")) for pol in ("VV", "VH")}
    _, cmr_data, cmr_meta = read(CMR, {"provider": "ASF", "granule_ur": name + "-RAW"})
    granule, = json.loads(cmr_data)["items"]
    cmr_meta["concept_id"] = granule["meta"]["concept-id"]
    asf_public_href = next(link["URL"] for link in granule["umm"]["RelatedUrls"]
                           if link.get("Type") == "GET DATA")
    _, eodc_data, eodc_meta = read(EODC + name + ".SAFE")
    assets = json.loads(eodc_data)["assets"]
    paths = {"cdse_zip": raw_url + "/$zip"}
    paths.update({"cdse_" + k: v["Nodes"]["uri"].removesuffix("/Nodes") + "/$value"
                  for k, v in signals.items()})
    paths.update({"eodc_" + k: assets[k]["href"] for k in signals})
    checks = {key: read(url, prefix=True)[2] for key, url in paths.items()}
    initial, _, checks["asf_zip"] = read(asf_public_href, prefix=True)
    target = initial.headers["Location"]
    assert urlsplit(target).hostname == "sentinel1.asf.alaska.edu"
    _, _, checks["asf_file_server"] = read(target, prefix=True)
    return {
        "official_product": {k: public[k] for k in ("Name", "Id", "S3Path", "Online", "ContentDate",
                                                    "ContentLength")},
        "available_forms": [{k: row.get(k) for k in ("FormatType", "ContentLength", "DownloadLink",
                                                     "EvictionDate")}
                            for row in public["Locations"]],
        "catalogue_reads": {"cdse": cdse, "creodias": creo, "cdse_safe_nodes": node_record,
                            "asf": cmr_meta, "eodc": eodc_meta},
        "raw_nodes": {k: {field: v[field] for field in ("Name", "ContentLength")}
                      for k, v in signals.items()},
        "prefix_reads": checks,
    }


def instant(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=5) as pool:
        running = {k: pool.submit(run_product, v) for k, v in NAMES.items()}
        b = pool.submit(read, CMR, BURST_QUERY)
        f = pool.submit(read, CDSE, {
            "$filter": "startswith(Name,'S1C_IW_RAW__0SDV_20261209T051') and contains(Name,'_015641_')",
            "$top": 4,
        })
        truth = {d: pool.submit(read, MNSW + d,
                                {k: "ITRAN", "startDate": "2026-12-05"},
                                False, "it-IT,it;q=0.9,en;q=0.7")
                 for d, k in [("arrivals", "arrivalPort"), ("departures", "departurePort")]}
        products = {k: v.result() for k, v in running.items()}
        _, data, burst = b.result()
        rows = json.loads(data)["items"]
        assert len(rows) < BURST_QUERY["page_size"]
        burst["results"] = [burst_detail(row) for row in rows]
        _, data, future = f.result()
        future["matching_products"] = len(json.loads(data)["value"])
        truth_metadata = {k: v.result()[2] for k, v in truth.items()}
    for row in burst["results"]:
        row["contained_in_parent_catalogue_times"] = {
            k: instant(v["official_product"]["ContentDate"]["Start"]) <=
            instant(row["BeginningDateTime"]) and instant(row["EndingDateTime"]) <=
            instant(v["official_product"]["ContentDate"]["End"]) for k, v in products.items()
        }
    reads = [row for v in products.values() for row in v["prefix_reads"].values()]
    science = sum(row["body_bytes"] for row in reads if row["status"] in (200, 206))
    output = {"products": products, "fixed_points_lon_lat": FIXED_POINTS, "focused_bursts": burst,
              "planned_015641_raw_query": future, "mnsw_20261205": truth_metadata,
              "successful_raw_object_bytes": science, "formal_scoreable_area_km2": 0}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
