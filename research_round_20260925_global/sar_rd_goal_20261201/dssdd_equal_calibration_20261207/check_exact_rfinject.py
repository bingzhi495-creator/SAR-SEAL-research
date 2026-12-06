"""Check ordinary ESA RFInject metadata for the RAW slices that overlap DSSDD BA1E."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests


CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RF = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"
SLC = "S1A_IW_SLC__1SDV_20210326T095453_20210326T095520_037168_046065_BA1E"
RF_CONTROL = "s1a-iw-raw-s-hh-20240116t204634-20240116t204707-052137-064d52.zarr"


def get(url, cap, params=None, probe=False):
    with requests.Session() as session:
        session.auth = lambda request: request
        headers = {"Accept-Encoding": "identity"}
        if probe:
            headers["Range"] = f"bytes=0-{cap-1}"
        with session.get(url, params=params, headers=headers, timeout=(7, 22),
                         stream=True, allow_redirects=False) as response:
            data = response.raw.read(cap if probe else cap+1, decode_content=True)
            if len(data)>cap:
                raise ValueError("Public metadata exceeds retrieval cap")
            dest = urlsplit(response.headers.get("Location", ""))
            return data, {"publisher_url": url, "http_status": response.status_code,
                          "body_bytes_read": len(data), "redirect_host": dest.hostname}


def timestamps(product):
    start, stop = product.split("_")[-5:-3]
    return [datetime.strptime(value, "%Y%m%dT%H%M%S") for value in (start, stop)]


def range_check(name):
    body, receipt = get(RF + quote(name+"/",safe=""), 16000, params={"recursive":"false"})
    if receipt["http_status"] != 200:
        raise ValueError("Public RFInject listing request failed.")
    tree = json.loads(body)
    if any(not row["path"].startswith(name+"/") for row in tree):
        raise ValueError("The API returned entries outside the exact prefix.")
    return name, receipt | {"listed_children":len(tree),
                            "root_zarr_metadata_listed":any(row["path"] == name+"/zarr.json" for row in tree)}


def run(output):
    start, stop = timestamps(SLC)
    query = {"provider":"ASF","producer_granule_id[]":"S1A_IW_RAW__*_037168_046065_*",
             "options[producer_granule_id][pattern]":"true","page_size":100}
    body, receipt = get(CMR, 400000, params=query)
    if receipt["http_status"] != 200:
        raise ValueError("NASA CMR metadata query was unsuccessful")
    candidates = {}
    for entry in json.loads(body)["feed"]["entry"]:
        raw = entry["producer_granule_id"]
        if not entry["title"].endswith("-RAW") or raw.split("_")[-3:-1]!=["037168","046065"]:
            continue
        raw_start, raw_stop = timestamps(raw)
        overlap = (min(raw_stop,stop)-max(raw_start,start)).total_seconds()
        if overlap>0:
            suffix = "-".join(raw.lower().split("_")[-5:-1])+".zarr"
            candidates[raw] = {"cmr_granule_id":entry["id"],"time_overlap_integer_seconds":overlap,
                               "public_rfinject_keys":[f"s1a-iw-raw-s-{pol}-{suffix}" for pol in ("vv","vh")]}
    if len(candidates)!=3:
        raise ValueError("Expected three matching official RAW time windows")
    test_objects = [key for row in candidates.values() for key in row["public_rfinject_keys"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = dict(pool.map(range_check, [RF_CONTROL,*test_objects]))
    if not checks[RF_CONTROL]["root_zarr_metadata_listed"]:
        raise ValueError("The ordinary public RFInject positive listing control did not contain its root metadata.")
    output.write_text(json.dumps({"source_SLC":SLC,"official_cmr_receipt":receipt |
        {"response_sha256":sha256(body).hexdigest(),"public_query":query},
        "matching_RAW_catalogue_entries":candidates,"ordinary_public_metadata_probes":checks,
        "any_exact_same_capture_metadata_visible":any(checks[key]["listed_children"] > 0 for key in test_objects),
        "waveform_bytes_read":0},indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    run(cli.parse_args().output)
