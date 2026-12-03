"""Audit official Barcelona Level-0 metadata and headers without authenticating or reading a radar body."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests

STEM = "S1A_IW_RAW__0SDV_20241231T060134_20241231T060206_057232_070A23_7391"
SAFE = STEM + ".SAFE"
UUID = "13eb4ce9-18bc-45f3-bcc6-0b960c3428bd"
PREFIX = f"/eodata/Sentinel-1/SAR/IW_RAW__0S/2024/12/31/{SAFE}/"
INDEX = "s1a-iw-raw-s-vv-20241231t060134-20241231t060206-057232-070a23-index.dat"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CREODIAS = "https://datahub.creodias.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
NEWARK = ("https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/"
          "98e6efff-2fe1-4603-848d-7fb4599cd8d9/2025-09-21-02-56-57_UMBRA-08/"
          "2025-09-21-02-56-57_UMBRA-08_CPHD.cphd")


def response_metadata(url, method, params=None, metadata_cap=30000):
    """Use anonymous GET only for catalog JSON and HEAD for files."""
    with requests.Session() as session:
        session.trust_env = False
        with session.request(method, url, params=params, stream=True, allow_redirects=False,
                             timeout=(5, 10), headers={"Accept-Encoding": "identity"}) as response:
            report = {"http_status": response.status_code, "body_bytes": 0,
                      "content_length": response.headers.get("Content-Length"),
                      "etag": response.headers.get("ETag"),
                      "accept_ranges": response.headers.get("Accept-Ranges"),
                      "location_host": urlsplit(response.headers.get("Location", "")).hostname}
            if method == "HEAD" or response.status_code != 200:
                return report, None
            if "json" not in response.headers.get("Content-Type", ""):
                raise ValueError("Expected only public JSON catalogue metadata")
            raw = response.raw.read(metadata_cap + 1)
            if len(raw) > metadata_cap:
                raise ValueError("Catalogue response exceeded the metadata byte cap")
            report["body_bytes"] = len(raw)
            return report, json.loads(raw)


def locations(base):
    route = base + f"({UUID})"
    report, doc = response_metadata(route, "GET", {"$expand": "Locations"})
    if doc:
        if doc["Id"] != UUID or doc["Name"] != SAFE:
            raise ValueError("Catalogue returned a different product")
        keys = ("FormatType", "S3Path", "ContentLength", "DownloadLink")
        entries = [{k: loc[k] for k in keys} for loc in doc["Locations"]]
        report.update(product_uuid=UUID, product_name=SAFE, online=doc["Online"],
                      locations=entries, distinct_locations=len({tuple(x.items()) for x in entries}))
    return report


def cmr_resources():
    report, doc = response_metadata(CMR, "GET", {"provider": "ASF", "producer_granule_id": STEM,
                                                 "page_size": 5})
    if doc:
        report.update(hits=doc["hits"], records=[{
            "granule_ur": d["umm"]["GranuleUR"], "concept_id": d["meta"]["concept-id"],
            "metadata_delivery_links": [{"type": link["Type"], "scheme": urlsplit(link["URL"]).scheme,
                                         "host": urlsplit(link["URL"]).hostname}
                                        for link in d["umm"].get("RelatedUrls", [])
                                        if link["Type"].startswith("GET DATA")],
        } for d in doc["items"]])
    return report


def rfinject_snapshot(path):
    names = json.loads(path.read_bytes())
    target = datetime(2024, 12, 31, 6, 1, 34, tzinfo=timezone.utc)
    stamps = [datetime.strptime(name.split("-")[5].upper(), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
              for name in names]
    return {"inventory_count": len(names), "same_date": sum(t.date() == target.date() for t in stamps),
            "same_orbit_and_datatake": sum("057232" in n and "070a23" in n.lower() for n in names),
            "within_180_seconds": sum(abs((t - target).total_seconds()) <= 180 for t in stamps)}


def audit():
    heads = {
        "cdse_vv_index": "https://eodata.dataspace.copernicus.eu" + PREFIX + INDEX,
        "cdse_ams_vv_index": "https://eodata.ams.dataspace.copernicus.eu" + PREFIX + INDEX,
        "cdse_manifest": "https://eodata.dataspace.copernicus.eu" + PREFIX + "manifest.safe",
        "creodias_vv_index": "https://eodata.cloudferro.com" + PREFIX + INDEX,
        "asf_iso_metadata": "https://datapool.asf.alaska.edu/METADATA_RAW/SA/" + STEM + ".iso.xml",
        "newark_cphd_header_only": NEWARK,
    }
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {"cdse": pool.submit(locations, CDSE), "creodias": pool.submit(locations, CREODIAS),
                "asf_cmr": pool.submit(cmr_resources)}
        jobs.update({name: pool.submit(lambda endpoint: response_metadata(endpoint, "HEAD")[0], url)
                     for name, url in heads.items()})
        output = {}
        for name, job in jobs.items():
            try:
                output[name] = job.result()
            except (requests.RequestException, ValueError, KeyError) as error:
                output[name] = {"terminal": type(error).__name__}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rfinject-names", type=Path, help="Optional previously saved public RFInject name list")
    parsed = parser.parse_args()
    evidence = audit()
    if parsed.rfinject_names:
        evidence["rfinject_snapshot"] = rfinject_snapshot(parsed.rfinject_names)
    print(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False))
