"""Check exact A86F anonymous availability and E717 product lineage, without waveform reads."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree
import json

import requests

HERE = Path(__file__).resolve().parent
RAW = "S1A_IW_RAW__0SDV_20241026T050813_20241026T050845_056269_06E3F0_A86F"
CONTROL = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7"
GRD = "S1A_IW_GRDH_1SDV_20241026T050816_20241026T050841_056269_06E3F0_E717"
BASE = "https://huggingface.co"
BUCKET = "ESA-philab/RFInject-v1-L0"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
GRD_MANIFEST = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
                f"GRD/2024/10/26/IW/DV/{GRD}/manifest.safe")


def get(url, params=None, limit=120000, headers_only=False):
    """Bound bytes and avoid credential helper configuration."""
    with requests.Session() as session:
        with session.get(url, params=params, auth=lambda request: request,
                         timeout=(8, 18), allow_redirects=False, stream=True,
                         headers={"Range": "bytes=0-0"} if headers_only else None) as response:
            location = urlsplit(response.headers.get("Location", ""))
            meta = {
                "request": response.request.url,
                "status": response.status_code,
                "location_host": location.hostname,
                "location_path": location.path or None,
                "content_type": response.headers.get("Content-Type"),
                "content_length": response.headers.get("Content-Length"),
                "content_range": response.headers.get("Content-Range"),
            }
            if headers_only or (response.status_code != 200 and response.status_code != 206):
                return meta, b""
            raw = response.raw.read(limit + 1, decode_content=True)
            if len(raw) > limit:
                raise ValueError(f"Byte limit exceeded by {url}")
            meta.update(bytes_read=len(raw), sha256=sha256(raw).hexdigest())
            return meta, raw


def catalogue_cmr(name):
    access, raw = get(ASF, {"provider": "ASF", "producer_granule_id": name})
    rows = json.loads(raw)["feed"]["entry"] if raw else []
    matches = []
    for row in rows:
        links = [
            urlsplit(item["href"])._replace(query="", fragment="").geturl()
            for item in row.get("links", []) if "data#" in item.get("rel", "") and item.get("href")
        ]
        matches.append({"id": row["id"], "title": row["title"], "time_start": row["time_start"],
                        "time_end": row["time_end"], "links": links})
    return {"access": access, "matches": matches}


def catalogue_cdse(name):
    access, raw = get(CDSE, {"$filter": f"Name eq '{name}.SAFE'",
                            "$select": "Id,Name,ContentLength,ContentDate,Online,S3Path",
                            "$expand": "Locations"})
    rows = json.loads(raw)["value"] if raw else []
    return {"access": access, "matches": rows}


def get_manifest():
    access, raw = get(GRD_MANIFEST)
    if not raw:
        return {"access": access}
    root = ElementTree.fromstring(raw)
    attrs = [item.attrib["name"].rsplit("/", 1)[-1] for item in root.iter() if "name" in item.attrib]
    return {"access": access, "raw_resources": sorted({name for name in attrs if "_RAW_" in name})}


def bucket_product(stem):
    def zarr(pol):
        return (f"s1a-iw-raw-s-{pol}-{stem}.zarr")
    lookup = {}
    for pol in ("vv", "vh"):
        product = zarr(pol)
        listing, raw_list = get(f"{BASE}/api/buckets/{BUCKET}/tree/{product}",
                                params={"limit": 10, "recursive": "false"}, limit=30000)
        paths = json.loads(raw_list) if raw_list else []
        public_entries = [row.get("path") for row in paths] if isinstance(paths, list) else []
        echo_url = f"{BASE}/buckets/{BUCKET}/resolve/{product}/burst_0/echo/zarr.json"
        metadata, raw_array = get(echo_url, limit=4096)
        host = metadata["location_host"] or ""
        if host in {"huggingface.co", "cdn-lfs.huggingface.co", "cdn-lfs-us-1.hf.co"} or (
            host.startswith("cas-bridge.") and host.endswith(".hf.co")
        ):
            with requests.Session() as client:
                with client.get(echo_url, auth=lambda request: request, timeout=(8, 18),
                                stream=True) as result:
                    raw_array = result.raw.read(4097, decode_content=True) if result.ok else b""
                    if len(raw_array) > 4096:
                        raise ValueError(f"Unexpected array metadata size for {product}")
                    metadata.update(final_status=result.status_code,
                                    final_host=urlsplit(result.url).hostname)
                    if raw_array:
                        metadata.update(bytes_read=len(raw_array), sha256=sha256(raw_array).hexdigest())
        array = json.loads(raw_array) if raw_array else {}
        lookup[pol] = {"directory": product, "listing": listing, "entries": public_entries,
                       "array_metadata": metadata,
                       "array_shape": array.get("shape"), "array_type": array.get("data_type")}
    return lookup


def bucket_root():
    access, raw = get(f"{BASE}/api/buckets/{BUCKET}/tree",
                      params={"limit": 200, "recursive": "false"}, limit=100000)
    entries = json.loads(raw) if raw else []
    names = [row["path"] for row in entries if row.get("path", "").endswith(".zarr")]
    selected = [name for name in names if "20241026" in name or "056269-06e3f0" in name]
    return {"access": access, "zarr_count_in_response": len(names), "same_date_or_datatake": selected}


def archive_gates(raw_cmr, raw_cdse):
    results = {}
    for row in raw_cmr:
        for url in row["links"]:
            if urlsplit(url).hostname != "datapool.asf.alaska.edu":
                continue
            key = "asf_a86f_zip" if url.endswith(".zip") else "asf_a86f_iso"
            hop, _ = get(url, headers_only=True)
            results[key] = [hop]
            if hop["location_host"] == "sentinel1.asf.alaska.edu" and hop["location_path"]:
                next_url = urljoin("https://sentinel1.asf.alaska.edu", hop["location_path"])
                results[key].append(get(next_url, headers_only=True)[0])
    if raw_cdse:
        product_id = raw_cdse[0]["Id"]
        endpoint = f"https://download.dataspace.copernicus.eu/odata/v1/Products({product_id})"
        node, raw = get(endpoint + "/Nodes")
        results["cdse_a86f_nodes"] = node
        if raw:
            nodes = json.loads(raw).get("result", [])
            results["cdse_a86f_node_names"] = [entry.get("Name") for entry in nodes]
            if [entry.get("Name") for entry in nodes] == [RAW + ".SAFE"]:
                safe_node = endpoint + f"/Nodes({RAW}.SAFE)"
                list_access, listed_raw = get(safe_node + "/Nodes")
                results["cdse_a86f_safe_contents"] = list_access
                if listed_raw:
                    listing = json.loads(listed_raw).get("result", [])
                    results["cdse_a86f_safe_node_names"] = [entry.get("Name") for entry in listing]
                    for entry in listing:
                        name = entry.get("Name", "")
                        if name.endswith(".dat") and ("-vv-" in name or "-vh-" in name):
                            results[f"cdse_echo_{'vv' if '-vv-' in name else 'vh'}"] = get(
                                safe_node + f"/Nodes({name})/$value", headers_only=True)[0]
        for suffix in ("value", "zip"):
            results[f"cdse_a86f_{suffix}"] = get(endpoint + "/$" + suffix, headers_only=True)[0]
    return results


def run():
    jobs = {
        "a86f_cmr": (catalogue_cmr, RAW),
        "44a7_cmr": (catalogue_cmr, CONTROL),
        "e717_cmr": (catalogue_cmr, GRD),
        "a86f_cdse": (catalogue_cdse, RAW),
        "44a7_cdse": (catalogue_cdse, CONTROL),
        "e717_cdse": (catalogue_cdse, GRD),
        "a86f_bucket": (bucket_product, "20241026t050813-20241026t050845-056269-06e3f0"),
        "44a7_bucket": (bucket_product, "20241026t050838-20241026t050910-056269-06e3f0"),
        "bucket_root": (bucket_root,),
        "e717_manifest": (get_manifest,),
    }
    results = {}
    with ThreadPoolExecutor(max_workers=9) as executor:
        pending = {key: executor.submit(job[0], *job[1:]) for key, job in jobs.items()}
        for key, future in pending.items():
            try:
                results[key] = future.result()
            except (ValueError, requests.RequestException) as error:
                results[key] = {"error": error.__class__.__name__, "detail": str(error)}
    raw_cmr = results["a86f_cmr"].get("matches", [])
    grd_cmr = results["e717_cmr"].get("matches", [])
    def exact_duration(first, last):
        def utc(value):
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        start = max(utc(item["time_start"]) for item in (first, last))
        end = min(utc(item["time_end"]) for item in (first, last))
        return max(0, (end - start).total_seconds())
    if raw_cmr and grd_cmr:
        results["catalogue_common_utc_s"] = exact_duration(raw_cmr[0], grd_cmr[0])
    rows = results["a86f_cdse"].get("matches", [])
    results["a86f_binary_gate_probes"] = archive_gates(raw_cmr, rows)
    results["waveform_bytes_read"] = 0
    return results


if __name__ == "__main__":
    output = json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (HERE / "receipt.json").write_text(output, encoding="utf-8")
    print(f"Wrote {HERE / 'receipt.json'}")
