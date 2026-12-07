"""Bounded anonymous discovery and asset reads for one public Sentinel-1 product."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlparse

import requests

RAW = "S1A_IW_RAW__0SDV_20200616T181808_20200616T181841_033046_03D3F4_8D3A"
GRD = "S1A_IW_GRDH_1SDV_20200616T181812_20200616T181837_033046_03D3F4_9027"
CREO = "https://datahub.creodias.eu/odata/v1/Products"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
EODC = "https://catalogue.services.eodc.eu/collections/S1_RAW"
CATALOG_CAP = 128 * 1024
PREFIX_BYTES = 256
PUBLIC_HOSTS = {
    "datahub.creodias.eu", "zipper.creodias.eu",
    "catalogue.dataspace.copernicus.eu", "catalogue.services.eodc.eu",
    "data.eodc.eu",
}


def read(url, params=None, asset=False):
    """Do not load account credentials. Allow documented HTTPS hosts only."""
    headers = {"Accept-Encoding": "identity"}
    if asset:
        headers["Range"] = f"bytes=0-{PREFIX_BYTES-1}"
    redirects = []
    with requests.Session() as session:
        session.trust_env = False
        for _ in range(3):
            if urlparse(url).netloc not in PUBLIC_HOSTS or urlparse(url).scheme != "https":
                raise ValueError(f"Unexpected archive host: {url}")
            with session.get(url, params=params, headers=headers, timeout=(6, 15),
                             stream=True, allow_redirects=False) as response:
                if response.is_redirect:
                    redirects.append({"status": response.status_code, "url": response.url})
                    url = response.headers["Location"]
                    params = None
                    continue
                data = response.raw.read(PREFIX_BYTES if asset else CATALOG_CAP,
                                         decode_content=True)
                report = {
                    "status": response.status_code,
                    "url": response.url, "redirects": redirects, "body_bytes": len(data),
                    "content_type": response.headers.get("Content-Type"),
                    "content_range": response.headers.get("Content-Range"),
                }
                if asset:
                    report["requested_range"] = headers["Range"]
                    if response.status_code in (200, 206):
                        report["prefix_sha256"] = sha256(data).hexdigest()
                    else:
                        try:
                            error = json.loads(data)
                            report["error"] = next((error[key] for key in
                                                    ("detail", "message", "description")
                                                    if key in error), None)
                        except ValueError:
                            pass
                    return report, None
                return report, json.loads(data)
    raise ValueError("Too many redirects")


def fields(product):
    return {key: product[key] for key in ("Id", "Name", "S3Path", "ContentLength", "Online")}


def exact(url, name, expand=None):
    params = {"$filter": f"Name eq '{name}.SAFE'", "$top": 2}
    if expand:
        params["$expand"] = expand
    transport, response = read(url, params)
    record = response["value"]
    assert len(record) == 1 and record[0]["Name"] == name + ".SAFE"
    return transport, record[0]


def main():
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            "creodias_raw": pool.submit(exact, CREO, RAW, "Locations"),
            "creodias_grd": pool.submit(exact, CREO, GRD),
            "cdse_raw": pool.submit(exact, CDSE, RAW),
            "eodc_raw_collection": pool.submit(read, EODC),
            "eodc_raw_exact": pool.submit(read, f"{EODC}/items/{RAW}.SAFE"),
        }
        result = {key: task.result() for key, task in futures.items()}
        output = {key: value[0] for key, value in result.items()}
        for key in ("creodias_raw", "creodias_grd", "cdse_raw"):
            output[key]["record"] = fields(result[key][1])
        product = result["creodias_raw"][1]
        assert fields(product) == fields(result["cdse_raw"][1])
        output["creodias_raw"]["locations"] = [{
            key: row.get(key) for key in ("FormatType", "DownloadLink", "ContentLength")
        } for row in product["Locations"]]
        eodc_item = result["eodc_raw_exact"][1]
        assert eodc_item["id"].removesuffix(".SAFE") == RAW
        output["eodc_raw_exact"]["item_id"] = eodc_item["id"]
        output["eodc_raw_exact"]["asset_keys"] = sorted(eodc_item["assets"])
        output["eodc_raw_collection"]["collection_id"] = result["eodc_raw_collection"][1]["id"]
        root_meta, roots = read(f"{CREO}({product['Id']})/Nodes")
        safe_meta, safe = read(roots["result"][0]["Nodes"]["uri"])
        output["creodias_root"] = root_meta
        output["creodias_safe_nodes"] = safe_meta
        safe_meta["children"] = [{
            key: row[key] for key in ("Name", "ContentLength", "ChildrenNumber")
        } for row in safe["result"]]
        asset_urls = {}
        for pol in ("VV", "VH"):
            pol_nodes = [row for row in safe["result"]
                         if f"-s-{pol.lower()}-" in row["Name"]
                         and row["Name"].endswith("-03d3f4.dat")]
            assert len(pol_nodes) == 1
            node = pol_nodes[0]["Nodes"]["uri"]
            assert node.endswith("/Nodes")
            asset_urls["creodias_" + pol.lower()] = node[:-len("/Nodes")] + "/$value"
            asset_urls["eodc_" + pol.lower()] = eodc_item["assets"][pol]["href"]
        asset_urls["creodias_extracted"] = product["Locations"][0]["DownloadLink"]
        asset_urls["eodc_manifest"] = eodc_item["assets"]["manifest.safe"]["href"]
        futures = {key: pool.submit(read, url, None, True) for key, url in asset_urls.items()}
        for key, task in futures.items():
            output[key] = task.result()[0]
    metadata_keys = (*result, "creodias_root", "creodias_safe_nodes")
    output["summary"] = {
        "catalogue_response_bytes": sum(output[key]["body_bytes"] for key in metadata_keys),
        "asset_response_bytes": sum(output[key]["body_bytes"] for key in asset_urls),
        "successful_raw_object_body_bytes": sum(
            output[key]["body_bytes"] for key in asset_urls if key.endswith(("_vv", "_vh"))
            and output[key]["status"] in (200, 206)),
    }
    target = Path(__file__).with_name("receipt.json")
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
