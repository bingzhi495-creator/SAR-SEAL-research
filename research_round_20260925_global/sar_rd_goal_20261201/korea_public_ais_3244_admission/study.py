
"""Verify the full public Korean AIS sample against the open Yellow Sea 3244 RAW scene."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy

import requests
from bs4 import BeautifulSoup
from shapely.geometry import Point


ID = "15129186"
UDDI = "uddi:2762dfc8-b8ae-4e17-8a44-86f39f480203"
PORTAL = "https://www.data.go.kr"
DETAIL = PORTAL + f"/data/{ID}/fileData.do?recommendDataYn=Y"
CATALOGUE = PORTAL + f"/catalog/{ID}/fileData.json"
OPENAPI = f"https://infuser.odcloud.kr/oas/docs?namespace={ID}/v1"
API_PATH = f"/{ID}/v1/{UDDI}"
PUBLIC_API = "https://api.odcloud.kr/api" + API_PATH
FILE_META_PATH = "/tcs/dss/selectFileDataDownload.do"
CSV_URL = PORTAL + "/cmm/cmm/fileDownload.do"
ECHO = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
        "s1b-iw-raw-s-vh-20211214t220531-20211214t220558-030027-0395d6.zarr/burst_11/echo/zarr.json")
RAW = "S1B_IW_RAW__0SDV_20211214T220531_20211214T220558_030027_0395D6_3244"


def get(url, params=None, limit=30_000, headers=None):
    with requests.get(url, params=params, headers=headers, auth=lambda r: r, stream=True,
                      timeout=(6, 14)) as response:
        body = response.raw.read(limit + 1, decode_content=True)
        if len(body) > limit:
            raise ValueError(f"Response exceeds {limit} bytes")
        record = {
            "url": url, "status": response.status_code, "bytes": len(body),
            "sha256": sha256(body).hexdigest(),
        }
    return body, record


def source_files():
    params = {"publicDataPk": ID, "publicDataDetailPk": UDDI, "atchFileId": "",
              "fileDetailSn": "1", "publicDataTyCode": "PR0051", "url": FILE_META_PATH}
    headers = {"Referer": DETAIL, "X-Requested-With": "XMLHttpRequest"}
    with ThreadPoolExecutor(6) as pool:
        requests_to_make = {
            "portal": (DETAIL, None, 250_000, None), "schema": (CATALOGUE, None, 30_000, None),
            "openapi": (OPENAPI, None, 30_000, None),
            "anonymous_api": (PUBLIC_API, {"page": 1, "perPage": 1}, 30_000, None),
            "csv_manifest": (PORTAL + FILE_META_PATH, params, 30_000, headers),
            "public_vh_array_metadata": (ECHO, None, 30_000, None),
        }
        acquired = {key: pool.submit(get, *args) for key, args in requests_to_make.items()}
        result = {key: fut.result() for key, fut in acquired.items()}
        public_entry = json.loads(result["csv_manifest"][0])
        if not public_entry["status"]:
            raise ValueError("The published attachment did not resolve")
        download = {k: public_entry[k] for k in ("atchFileId", "fileDetailSn")}
        named = {**download, "dataNm": public_entry["dataSetFileDetailInfo"]["dataNm"]}
        p1 = pool.submit(get, CSV_URL, download, 30_000, {"Referer": DETAIL})
        p2 = pool.submit(get, CSV_URL, named, 30_000, {"Referer": DETAIL})
        result["csv"], result["csv_named_repeat"] = p1.result(), p2.result()
    return result, public_entry


def position_counts(rows, divisor, footprint):
    points = [(int(r["\uacbd\ub3c4"]) / divisor, int(r["\uc704\ub3c4"]) / divisor) for r in rows]
    valid = [(lon, lat) for lon, lat in points if -180 <= lon <= 180 and -90 <= lat <= 90]
    return {
        "legal_geographic_positions": len(valid),
        "aggregate_extent": [round(x, 5) for x in
                             (min(lon for lon, _ in points), min(lat for _, lat in points),
                              max(lon for lon, _ in points), max(lat for _, lat in points))],
        "inside_official_raw_polygon": sum(footprint.covers(Point(*point)) for point in valid),
    }


def summarize(result, public_entry, cache):
    proofs = {k: v[1] for k, v in result.items()}
    if any(r["status"] != (401 if key == "anonymous_api" else 200) for key, r in proofs.items()):
        raise ValueError("An endpoint changed its observed anonymous behavior")
    property_document = json.loads(result["openapi"][0])
    operations = property_document["paths"][API_PATH]["get"]
    parameters = [p["name"] for p in operations["parameters"]]
    doc_text = BeautifulSoup(result["portal"][0], "html.parser").get_text(" ", strip=True)
    divisor_in_page = "/60,000" in doc_text
    public_sample_only = "\uc0d8\ud50c \ub370\uc774\ud130 \uc678\uc5d0 \ub2e4\ub978 \uc81c\uacf5\uae30\uac04" in doc_text
    rows = list(csv.DictReader(io.StringIO(result["csv"][0].decode("cp949"))))
    if (result["csv"][0] != result["csv_named_repeat"][0] or len(rows) != 55
            or not divisor_in_page or not public_sample_only
            or parameters != ["page", "perPage", "returnType"]
            or int(public_entry["dataSetFileDetailInfo"]["atchFileCo"]) != len(rows)):
        raise ValueError("The published sample or its documentation changed")
    sample_dates = sorted({datetime.strptime(r["\uc218\uc2e0\uc2dc\uac04"].split()[0], "%y/%m/%d").date()
                           for r in rows})
    if [d.isoformat() for d in sample_dates] != ["2022-01-01"]:
        raise ValueError("Unexpected sample acquisition date")
    registry_tools = runpy.run_path(str(Path(__file__).resolve().parent.parent
                                         / "sarfish_holdout_honduras_reference" / "probe.py"))
    footprint = registry_tools["registry"](cache)[RAW]
    _, start, end = registry_tools["parse"](RAW)
    utc_start, utc_end = (registry_tools["utc"](value) for value in (start, end))
    packed = json.loads(result["public_vh_array_metadata"][0])
    array = packed["shape"]
    if packed["data_type"] != "complex64" or len(array) != 2:
        raise ValueError("Expected real public complex VH pulse metadata")
    # Even a conservative full-day timezone allowance leaves the sample outside the scene.
    earliest = datetime.combine(sample_dates[0], datetime.min.time(), tzinfo=timezone.utc)
    min_gap_days = (earliest - timedelta(hours=24) - utc_end).total_seconds() / 86_400
    return {
        "source": DETAIL, "official_archive_qualifier": "additional dates by request",
        "api_endpoint": PUBLIC_API, "anonymous_api_error_code": json.loads(result["anonymous_api"][0])["code"],
        "openapi_query_parameters": parameters, "public_csv_rows": len(rows),
        "public_sample_record_calendar_days": [d.isoformat() for d in sample_dates],
        "source_record_timezone_confirmed": False, "public_attachments_match_byte_for_byte": True,
        "raw_product": RAW, "raw_catalogue_start_end_utc": [utc_start.isoformat(), utc_end.isoformat()],
        "raw_catalogue_bounds": footprint.bounds, "raw_public_vh_array_shape": array,
        "lower_bound_days_between_sample_and_raw_with_24h_clock_allowance": min_gap_days,
        "source_documented_divisor_60000": position_counts(rows, 60_000, footprint),
        "standard_ais_angle_scale_600000_sensitivity": position_counts(rows, 600_000, footprint),
        "new_independent_scoring_ship_instances": 0, "new_raw_echo_samples_read": 0,
        "queries": proofs,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_public_catalogue_cache", type=Path)
    parser.add_argument("new_receipt", type=Path)
    args = parser.parse_args()
    result = summarize(*source_files(), args.ordinary_public_catalogue_cache)
    args.new_receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("public_csv_rows", "raw_public_vh_array_shape",
                                            "source_documented_divisor_60000",
                                            "standard_ais_angle_scale_600000_sensitivity")}))

