"""Check bounded official anonymous routes for an exact Sentinel-1 RAW match."""

from concurrent.futures import ThreadPoolExecutor
import json
from urllib.parse import urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup
import requests


RAW = "S1A_IW_RAW__0SDV_20200616T181808_20200616T181841_033046_03D3F4_8D3A"
GRD = "S1A_IW_GRDH_1SDV_20200616T181812_20200616T181837_033046_03D3F4_9027"
CDSE_ID = "697906a5-c51e-5c65-86ae-671122c332a9"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
CODE_DE = "https://catalogue.code-de.org/odata/v1/Products"
CODE_DE_DOWNLOAD = "https://download.code-de.org/odata/v1/Products"
EOPF = "https://stac.core.eopf.eodc.eu/collections"
LX = "https://data.aifactory.lu/en/datasets/0a571532-5dc0-11f1-b872-923d8e24dc48"
XVIEW = "https://iuu.xview.us"
CREODIAS = "https://finder.creodias.eu/resto/api/collections/Sentinel1/search.json"


def get(url, *, params=None, cap=65_536, range_bytes=False):
    headers = {"Accept-Encoding": "identity"}
    if range_bytes:
        headers["Range"] = "bytes=0-255"
    try:
        with requests.get(url, params=params, headers=headers, stream=True, allow_redirects=False,
                          auth=lambda request: request, timeout=(7, 13)) as response:
            proof = dict(url=response.url, status=response.status_code,
                         content_range=response.headers.get("Content-Range"),
                         location_host=urlsplit(response.headers.get("Location", "")).hostname)
            payload = response.raw.read(cap + 1, decode_content=True)
            proof.update(bytes=len(payload), crossed_cap=len(payload) > cap)
            if len(payload) > cap:
                return {}, proof
            try:
                record = json.loads(payload)
            except (ValueError, UnicodeError):
                record = payload
            return record, proof
    except (requests.RequestException, OSError) as error:
        return {}, dict(url=url, params=params, transport_error=type(error).__name__)


def nasa_route():
    record, proof = get(CMR, params={"concept_id": "G1856791004-ASF"})
    if proof.get("status") != 200:
        return {"metadata": proof}
    items = record.get("items", [])
    if len(items) != 1 or items[0]["umm"]["GranuleUR"] != RAW + "-RAW":
        raise ValueError("NASA CMR did not return the fixed granule")
    entries = items[0]["umm"]["RelatedUrls"]
    assets = [entry["URL"] for entry in entries if entry["Type"] == "GET DATA VIA DIRECT ACCESS"]
    if len(assets) != 1:
        raise ValueError("NASA CMR direct asset is not unique")
    asset = urlsplit(assets[0])
    if asset.scheme != "s3" or asset.path != f"/{RAW}.zip" or not asset.netloc.startswith("asf-"):
        raise ValueError("NASA did not advertise the expected immutable AWS object")
    url = f"https://{asset.netloc}.s3.us-west-2.amazonaws.com{asset.path}"
    content, echo = get(url, cap=8_192, range_bytes=True)
    if echo.get("status") in (401, 403) and isinstance(content, bytes):
        try:
            echo["provider_error_code"] = ElementTree.fromstring(content).findtext("Code")
        except ElementTree.ParseError:
            pass
    echo["verified_archive_prefix"] = bool(
        echo.get("status") == 206 and echo.get("content_range", "").startswith("bytes 0-255/")
        and isinstance(content, bytes) and len(content) == 256 and content.startswith(b"PK\x03\x04")
    )
    return {"metadata": proof, "authoritative_asset": assets[0], "anonymous_range": echo}


def code_de_route():
    outcome = {}
    for kind, name in (("exact_raw", RAW), ("exact_grd_transport_control", GRD)):
        record, evidence = get(CODE_DE, params={"$filter": f"Name eq '{name}.SAFE'", "$top": 2})
        if evidence.get("status") == 200 and isinstance(record, dict):
            evidence["hits"] = len(record["value"])
            evidence["names"] = [item["Name"] for item in record["value"]]
            if kind == "exact_raw" and evidence["names"] == [f"{RAW}.SAFE"]:
                item = record["value"][0]
                evidence["id"] = item["Id"]
                evidence["online"] = item.get("Online")
                outcome["exact_raw_nodes"] = product_nodes(CODE_DE, item["Id"], CODE_DE_DOWNLOAD)
        outcome[kind] = evidence
    return outcome


def cdse_route():
    record, metadata = get(f"{CDSE}({CDSE_ID})")
    if metadata.get("status") == 200 and isinstance(record, dict):
        metadata["catalogue_fields"] = {key: record[key] for key in ("Name", "Id", "Online", "ContentLength", "S3Path")}
    return dict(metadata=metadata, nodes=product_nodes(CDSE_DOWNLOAD, CDSE_ID, CDSE_DOWNLOAD))


def product_nodes(catalogue, product_id, download):
    root, root_proof = get(f"{catalogue}({product_id})/Nodes")
    node_proofs = {"root": root_proof}
    if (root_proof.get("status") in (301, 302, 307, 308) and catalogue != download
            and root_proof.get("location_host") == urlsplit(download).hostname):
        catalogue = download
        root, root_proof = get(f"{catalogue}({product_id})/Nodes")
        node_proofs["root_download"] = root_proof
    if root_proof.get("status") != 200 or not isinstance(root, dict):
        return node_proofs
    safe_nodes = [item for item in root["result"] if item["Name"] == f"{RAW}.SAFE"]
    if len(safe_nodes) != 1:
        raise ValueError("Node list did not confirm exact SAFE name")
    uri = safe_nodes[0]["Nodes"]["uri"]
    if not uri.startswith(f"{catalogue}({product_id})/Nodes("):
        raise ValueError("Node URI did not use the official catalogue service")
    nodes, children_proof = get(uri)
    node_proofs["exact_safe"] = children_proof
    if children_proof.get("status") == 200 and isinstance(nodes, dict):
        node_proofs["exact_safe"]["files"] = [
            dict(name=item["Name"], size=item["ContentLength"], children=item["ChildrenNumber"])
            for item in nodes["result"]
        ]
        vv = [item for item in nodes["result"] if item["Name"].startswith("s1a-iw-raw-s-vv-")
              and item["ContentLength"] > 800_000_000 and item["Name"].endswith(".dat")]
        if len(vv) != 1:
            raise ValueError("Exact SAFE has no unique VV measurement")
        child_uri = vv[0]["Nodes"]["uri"]
        if not child_uri.startswith(f"{catalogue}({product_id})/Nodes(") or not child_uri.endswith("/Nodes"):
            raise ValueError("VV node URI did not use the documented form")
        value_uri = download + child_uri[len(catalogue):-len("/Nodes")] + "/$value"
        data, measurement = get(value_uri, cap=8_192, range_bytes=True)
        measurement["exact_range_response"] = bool(
            measurement.get("status") == 206
            and measurement.get("content_range") == f"bytes 0-255/{vv[0]['ContentLength']}"
            and len(data) == 256)
        node_proofs["exact_vv_measurement"] = measurement
    return node_proofs


def eopf_route():
    record, proof = get(EOPF, cap=262_144)
    if proof.get("status") == 200 and isinstance(record, dict):
        proof["total_collections"] = len(record["collections"])
        proof["has_next_page"] = any(link["rel"] == "next" for link in record["links"])
        proof["sentinel_1_collections"] = sorted(row["id"] for row in record["collections"]
                                                  if row["id"].startswith("sentinel-1"))
    return proof


def xview_route():
    page, landing = get(f"{XVIEW}/", cap=524_288)
    if "transport_error" in landing:
        page, retry = get(f"{XVIEW}/", cap=524_288)
        landing = dict(retry, prior_transport_error=landing["transport_error"])
    if landing.get("status") == 200 and isinstance(page, bytes):
        html = BeautifulSoup(page.decode("utf-8"), "html.parser")
        landing["official_data_routes"] = sorted({
            (link.get_text(" ", strip=True), link.get("href")) for link in html.select("a[href]")
            if link.get("href") in ("/dataset", "/signup")
        })
    _, dataset = get(f"{XVIEW}/dataset")
    return dict(landing=landing, dataset=dataset)


def alternate_catalogues():
    _, resto = get(CREODIAS, params={"productIdentifier": f"{RAW}.SAFE", "maxRecords": 5})
    listing, lx = get(LX, cap=131_072)
    if lx.get("status") == 200 and isinstance(listing, bytes):
        lx["references_lsa_data_centre"] = b"www.lsa-datacenter.lu/" in listing
    return dict(creodias_exact_product=resto, luxembourg_catalogue=lx)


if __name__ == "__main__":
    checks = (nasa_route, code_de_route, cdse_route, eopf_route, xview_route, alternate_catalogues)
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = {check.__name__: workers.submit(check) for check in checks}
        print(json.dumps({name: future.result() for name, future in pending.items()}, indent=2))
