"""Bounded anonymous checks for the already identified Great Belt Level-0 archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests


PRODUCT = "S1A_IW_RAW__0SDV_20251122T165311_20251122T165343_061993_07C123_01CF"
UUID = "ececc5b1-24e1-49ba-afbe-2acdf0c43ed7"
ADJACENT = "S1A_IW_RAW__0SDV_20251122T165336_20251122T165408_061993_07C123_92CD"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
CREO = "https://datahub.creodias.eu/odata/v1/Products"
RF = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
EODC = "https://stac.eodc.eu/api/v1/collections"
ALLOWED = {"cmr.earthdata.nasa.gov", "datahub.creodias.eu", "zipper.creodias.eu",
           "download.dataspace.copernicus.eu", "datapool.asf.alaska.edu", "sentinel1.asf.alaska.edu",
           "asf-ngap2w-p-s1-raw-98779950.s3.us-west-2.amazonaws.com", "huggingface.co", "stac.eodc.eu"}
EMPTY_SHA = sha256(b"").hexdigest()


def anonymous_request(url, span, cap, params):
    exception = None
    for proxy in (True, False):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                session.auth = lambda request: request
                headers = {"Accept-Encoding": "identity"}
                if span:
                    headers["Range"] = "bytes=0-63"
                with session.get(url, params=params, headers=headers, stream=True, allow_redirects=False,
                                 timeout=(5, 9)) as response:
                    body = response.raw.read(cap + 1, decode_content=True)
                    if len(body) > cap:
                        raise ValueError("Declared per-response byte cap exceeded")
                    return response.status_code, response.headers, body
        except requests.RequestException as exc:
            exception = exc
    raise exception


def read(url, params=None, span=False, required=True):
    chain = []
    body = b""
    head = {}
    for _ in range(4):
        parsed = urlparse(url)
        if parsed.hostname not in ALLOWED or parsed.scheme != "https":
            break
        cap = 4096 if span else 450_000
        try:
            status, head, body = anonymous_request(url, span, cap, params)
        except requests.RequestException as exc:
            chain.append({"host": parsed.hostname, "transport_error": type(exc).__name__,
                          "bytes": 0, "sha256": EMPTY_SHA})
            break
        target = head.get("Location")
        chain.append({"host": parsed.hostname, "status": status, "bytes": len(body),
                      "sha256": sha256(body).hexdigest(), "content_range": head.get("Content-Range"),
                      "redirect_host": urlparse(urljoin(url, target)).hostname if target else None})
        if status in (301, 302, 303, 307, 308) and target:
            url, params = urljoin(url, target), None
            continue
        if not span and status == 200:
            return chain, json.loads(body), head
        break
    if not span and required:
        raise ValueError(f"Required public metadata unavailable from {urlparse(url).hostname}")
    return chain, None, head


def asf_catalog(product):
    proof, data, _ = read(CMR, {"provider": "ASF", "producer_granule_id": product, "page_size": 8})
    records = []
    for item in data["items"]:
        granule = item["umm"]["GranuleUR"]
        links = {u["Type"]: u["URL"] for u in item["umm"]["RelatedUrls"]
                 if u["Type"] in ("GET DATA", "GET DATA VIA DIRECT ACCESS")}
        records.append({"id": item["meta"]["concept-id"], "collection": item["meta"]["collection-concept-id"],
                        "granule_ur": granule, "links": links})
    raw, = (e for e in records if e["granule_ur"] == product + "-RAW")
    xml, = (e for e in records if e["granule_ur"] == product + "-METADATA_RAW")
    return {"lookup": proof, "science_zip": raw, "iso_xml_only": xml}


def asf():
    identified = asf_catalog(PRODUCT)
    raw = identified["science_zip"]
    source = urlparse(raw["links"]["GET DATA VIA DIRECT ACCESS"])
    s3_https = f"https://{source.netloc}.s3.us-west-2.amazonaws.com{source.path}"
    return identified | {
            "anonymous_raw_zip": read(raw["links"]["GET DATA"], span=True)[0],
            "anonymous_s3_https_url": s3_https,
            "anonymous_s3_https": read(s3_https, span=True)[0]}


def creodias():
    results = {}
    for field in ("Locations", "Assets"):
        lookup, data, _ = read(CREO, {"$filter": f"Name eq '{PRODUCT}.SAFE'",
                                      "$expand": field, "$top": 2})
        entry, = data["value"]
        if entry["Id"] != UUID or entry["Name"] != PRODUCT + ".SAFE":
            raise ValueError("CREODIAS identity mismatch")
        results[field.lower()] = entry[field]
        results[field.lower() + "_lookup"] = lookup
    results["online"] = entry["Online"]
    results["listed_bytes"] = entry["ContentLength"]
    base = f"{CREO}({UUID})"
    results["anonymous_product"] = read(base + "/$value", span=True)[0]
    results["node_root"], doc, _ = read(base + "/Nodes")
    root, = doc["result"]
    if root["Name"] != PRODUCT + ".SAFE":
        raise ValueError("Node root does not resolve to the identified product")
    results["node_tree"], doc, _ = read(root["Nodes"]["uri"])
    components = []
    for row in doc["result"]:
        name = row["Name"]
        if name != "manifest.safe" and not ("-vv-" in name.lower() and name.lower().endswith(".dat")):
            continue
        endpoint = row["Nodes"]["uri"].removesuffix("/Nodes") + "/$value"
        components.append({"name": name, "listed_bytes": row["ContentLength"],
                           "anonymous_range": read(endpoint, span=True)[0]})
    results["vv_and_manifest_components"] = components
    return results


def rfinject(prior_inventory):
    proof, tree, headers = read(RF, {"recursive": "false", "limit": 300})
    if "next" in headers.get("Link", ""):
        raise ValueError("Expected one complete root listing")
    names = {row["path"] for row in tree if row["type"] == "directory" and row["path"].endswith(".zarr")}
    old = set(json.loads(prior_inventory.read_bytes()))
    return {"lookup": proof, "root_entries": len(tree), "zarr_entries": len(names), "prior_zarr_entries": len(old),
            "prior_zarr_name_list_sha256": sha256(prior_inventory.read_bytes()).hexdigest(),
            "added": sorted(names - old), "removed": sorted(old - names),
            "target_matches": sorted(n for n in names if "20251122" in n or "061993" in n),
            "latest_sensing_day": max(n.split("-")[5][:8] for n in names), "pagination": False}


def eodc():
    proof, data, _ = read(EODC, required=False)
    ids = [c["id"] for c in data.get("collections", [])] if data else None
    return {"lookup": proof, "total_public_collections": len(ids) if ids is not None else None,
            "s1_l0_or_raw_id_matches": None if ids is None else
            [i for i in ids if any(x in i.lower() for x in ("sentinel1", "sentinel-1", "s1"))
             and any(x in i.lower() for x in ("level0", "-l0", "_l0", "raw"))]}


def run(inventory):
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {"asf": pool.submit(asf), "asf_adjacent_92cd_identity": pool.submit(asf_catalog, ADJACENT),
                "creodias": pool.submit(creodias),
                "rfinject": pool.submit(rfinject, inventory), "eodc_public_stac": pool.submit(eodc)}
        evidence = {k: f.result() for k, f in jobs.items()}
    return {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "product": PRODUCT, "cdse_uuid": UUID,
            "requested_range": "bytes=0-63", "retrievals": evidence,
            "raw_payload_saved": False, "login_attempted": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_public_product_name_inventory", type=Path)
    parser.add_argument("receipt", type=Path)
    a = parser.parse_args()
    a.receipt.write_text(json.dumps(run(a.prior_public_product_name_inventory), indent=2) + "\n",
                         encoding="utf-8")
