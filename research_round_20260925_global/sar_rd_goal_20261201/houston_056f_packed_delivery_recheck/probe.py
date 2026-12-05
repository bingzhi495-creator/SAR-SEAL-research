"""Read official Houston 056F archive locations and check anonymous package access."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests


PRODUCT = "S1A_IW_RAW__0SDV_20250102T001849_20250102T001922_057258_070B29_056F"
CDSE_ID = "9f8e6030-2ccd-4354-a634-29890faf92c9"
NASA_ID = "G3356398816-ASF"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
RF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
CASE = "s1a-iw-raw-s-{}-20250102t001849-20250102t001922-057258-070b29.zarr/zarr.json"
CONTROL = (
    "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"
    "s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr/burst_0/echo"
)


def safe_url(url):
    parts = urlsplit(url)
    return parts.scheme + "://" + parts.netloc + parts.path if parts.netloc else None


def probe(url, *, params=None, limit=4000, small_range=False):
    head = {"Range": "bytes=0-255", "Accept-Encoding": "identity"} if small_range else {}
    with requests.Session() as session:
        session.auth = lambda request: request
        try:
            with session.get(url, params=params, headers=head, stream=True, allow_redirects=False,
                             timeout=(8, 19)) as response:
                body = response.raw.read(limit + 1, decode_content=True)
                link = response.headers.get("Location", "")
                return body, {
                    "query": response.url, "status": response.status_code, "bytes_read": len(body),
                    "sha256": sha256(body).hexdigest(), "redirect_host": urlsplit(link).hostname,
                    "content_range": response.headers.get("Content-Range"),
                    "literal_archive_prefix": (
                        response.status_code == 206 and body.startswith(b"PK\x03\x04")
                        and response.headers.get("Content-Range", "").startswith("bytes 0-255/")
                    ),
                }, link
        except requests.RequestException as exc:
            return b"", {"query": url, "connection_result": type(exc).__name__}, ""


def run():
    locations = {"$filter": f"Name eq '{PRODUCT}.SAFE'", "$expand": "Locations", "$top": 3}
    zipper = f"https://download.dataspace.copernicus.eu/odata/v1/Products({CDSE_ID})/$zip"
    alternate = f"https://datahub.creodias.eu/odata/v1/Products({CDSE_ID})/$zip"
    mirror = f"https://datahub.eo-lab.org/odata/v1/Products({CDSE_ID})/$zip"
    with ThreadPoolExecutor(max_workers=7) as pool:
        cat = pool.submit(probe, CDSE, params=locations, limit=12000)
        direct = pool.submit(probe, zipper, small_range=True)
        creodias = pool.submit(probe, alternate, small_range=True)
        eolab = pool.submit(probe, mirror, small_range=True)
        rfs = {pol: pool.submit(probe, RF + CASE.format(pol), small_range=True) for pol in ("vv", "vh")}
        control = pool.submit(probe, CONTROL, params={"recursive": "false", "limit": 10})

    packet, meta, _ = cat.result()
    assert meta["status"] == 200 and meta["bytes_read"] < 12000
    product, = json.loads(packet)["value"]
    assert product["Name"] == PRODUCT + ".SAFE" and product["Id"] == CDSE_ID
    assert product["Online"] is True
    alt, alt_receipt, link = creodias.result()
    route = urlsplit(link)
    alternative_final = None
    if (
        alt_receipt.get("status") == 301
        and route.scheme == "https" and route.netloc == "zipper.creodias.eu"
        and route.path == f"/odata/v1/Products({CDSE_ID})/$zip" and not route.query and not route.fragment
    ):
        _, alternative_final, _ = probe(link, small_range=True)
    c, c_receipt, _ = control.result()
    assert c_receipt["status"] == 200
    positive_control_entries = {row["path"].rsplit("/", 1)[-1] for row in json.loads(c)}
    assert "zarr.json" in positive_control_entries
    routes = {
        "cdse_documented_packed": direct.result()[1],
        "creodias_documented_packed": alt_receipt,
        "creodias_canonical_packed": alternative_final,
        "eo_lab_documented_packed": eolab.result()[1],
        "rf_inject_exact_published_paths": {pol: future.result()[1] for pol, future in rfs.items()},
    }
    return {
        "product": PRODUCT, "NASA_scientific_raw_granule": NASA_ID,
        "cdse_product_id": CDSE_ID, "online_catalogue": product["Online"], "cdse_catalogue_receipt": meta,
        "content_date": product["ContentDate"], "publication_date": product["PublicationDate"],
        "locations": [
            {"format_type": row.get("FormatType"), "s3_path": row.get("S3Path"),
             "delivery_scheme_host_path": safe_url(row.get("DownloadLink") or "")}
            for row in product["Locations"]
        ],
        "bounded_delivery_route_results": routes,
        "published_Denmark_C1E0_echo_directory_positive_control": c_receipt | {"echo_zarr_metadata_listed": True},
        "new_Houston_native_measurement_bytes": 0,
        "engineering_scoring_status": "not_run",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
