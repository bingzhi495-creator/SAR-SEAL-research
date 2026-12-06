"""Verify fixed public Gulf ship chip parent overlap with the RFInject RAW catalogue."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

import requests


GULF_REV = "820ae84a00677d535c4db315adffb129b0d4a835"
GULF_ROOT = "https://huggingface.co/api/datasets/mshaya/sar-ship-gulf/tree/" + GULF_REV
RF_ROOT = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree?recursive=false&limit=1000"
GRD = re.compile(r"(S1[ABCD])_IW_GRDH_1SDV_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([A-F0-9]{6})_([A-F0-9]{4})")
RAW = re.compile(r"(s1[abcd])-iw-raw-s-(hh|hv|vv|vh)-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([a-f0-9]{6})\.zarr")
TEST_RAW = "s1a-iw-raw-s-vv-20241207t004040-20241207t004113-056879-06fc24.zarr"
RF_ASSET = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/" + TEST_RAW
ZENODO = "https://zenodo.org/api/records/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C1214470561-ASF&temporal=2024-12-07T00%3A33%3A52Z%2C2024-12-07T00%3A35%3A34Z&page_size=200"


def fetch(url, cap):
    for attempt in range(3):
        try:
            with requests.get(url, headers={"Accept-Encoding": "identity"}, stream=True, auth=lambda r: r,
                              timeout=(8,20)) as response:
                response.raise_for_status()
                raw = response.raw.read(cap+1, decode_content=True)
                if len(raw) > cap or response.links.get("next"):
                    raise ValueError("Incomplete or excessive catalogue response")
                receipt = dict(url=url, bytes=len(raw), sha256=sha256(raw).hexdigest(), http=response.status_code)
            break
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise

    return json.loads(raw), receipt


def signature(name, parser):
    fields = parser.fullmatch(name)
    if fields is None:
        raise ValueError("Unrecognized public Sentinel-1 product name")
    if parser is RAW:
        sat, _, first, last, orbit, take = fields.groups()
    else:
        sat, first, last, orbit, take, _ = fields.groups()
    stamp = lambda s: datetime.strptime(s.upper(), "%Y%m%dT%H%M%S")
    start, end = stamp(first), stamp(last)
    if end <= start:
        raise ValueError("Invalid archive acquisition time span")
    return (sat.upper(), orbit, take.upper()), (start,end)


def joins(radar, focused):
    matches = []
    for raw, (key, span) in radar.items():
        for grd, (k, period) in focused.items():
            if key == k:
                gap = (max(span[0], period[0]) - min(span[1], period[1])).total_seconds()
                matches.append(dict(raw=raw, grd=grd, nearest_gap_seconds=max(gap,0), spans_overlap=gap <= 0))
    return sorted(matches, key=lambda x:(x["nearest_gap_seconds"],x["grd"]))


def official_raw_access():
    doc, evidence = fetch(CMR, 200000)
    entries = doc["feed"]["entry"]
    result = []
    for entry in entries:
        name = entry.get("producer_granule_id", entry["title"])
        if "_056879_06FC24_" not in name:
            continue
        links = [x["href"] for x in entry["links"] if x["href"].endswith(".zip")
                 and x.get("rel", "").endswith("/data#")]
        url, = links
        if not url.startswith("https://datapool.asf.alaska.edu/RAW/SA/"):
            raise ValueError("Unexpected scientific archive origin")
        with requests.get(url, stream=True, headers={"Accept-Encoding": "identity", "Range": "bytes=0-0"},
                          timeout=(9,20), auth=lambda r: r) as response:
            statuses = [r.status_code for r in response.history] + [response.status_code]
            extent = response.headers.get("Content-Range")
            received = len(response.raw.read(1)) if response.status_code == 206 else 0
        result.append(dict(product=name, statuses=statuses, content_range=extent, science_bytes=received))
    if len(result) != 5:
        raise ValueError("Unexpected official nominal slices near the candidate GRD")
    return dict(catalogue=evidence, products=result, science_bytes=sum(x["science_bytes"] for x in result))


def main():
    locations = {"gulf_root": (GULF_ROOT + "?limit=100", 20000),
                 "gulf_parent_index": (GULF_ROOT + "/chips?limit=1000", 80000),
                 "rfinject_root": (RF_ROOT, 50000),
                 "slc_paper_record": (ZENODO + "20492437", 18000),
                 "grd_data_record": (ZENODO + "21000650", 18000),
                 "known_public_radar_echo_header": (RF_ASSET + "/burst_0/echo/zarr.json", 16000)}
    with ThreadPoolExecutor(4) as pool:
        fetched = dict(zip(locations, pool.map(lambda args: fetch(*args), locations.values()), strict=True))
    objects = {k:v[0] for k,v in fetched.items()}
    provenance = {k:v[1] for k,v in fetched.items()}
    raw = {x["path"]: signature(x["path"], RAW) for x in objects["rfinject_root"] if x["path"].endswith(".zarr")}
    gulf = {PurePosixPath(x["path"]).name:signature(PurePosixPath(x["path"]).name,GRD)
            for x in objects["gulf_parent_index"]}
    if len(raw) != 145 or len(gulf) != 194 or any(x["type"]!="directory" for x in objects["gulf_parent_index"]):
        raise ValueError("Source inventory does not match the scoped release")
    relevant = joins(raw, gulf)
    hdr = objects["known_public_radar_echo_header"]
    if (len(hdr["shape"]) != 2 or hdr["data_type"] != "complex64"):
        raise ValueError("The available original waveform metadata did not match the public definition")
    families = {k: sorted((f["key"],f["size"]) for f in objects[k]["files"])
                for k in ("slc_paper_record","grd_data_record")}
    official = official_raw_access()
    return dict(official_earlier_raw_access=official, receipts=provenance, rfinject_raw_products=len(raw), grd_parent_products=len(gulf),
                gulf_fixed_revision=GULF_REV, gulf_root_entries=sorted(x["path"] for x in objects["gulf_root"]),
                parent_products_by_mode={"IW_GRDH":len(gulf)}, close_nominal_datatake_pairs=relevant,
                exact_time_pairs=sum(x["spans_overlap"] for x in relevant), record_files=families,
                available_raw_echo_shape=hdr["shape"], available_raw_echo_dtype=hdr["data_type"],
                echo_science_bytes_read=official["science_bytes"], added_independently_scoreable_area_km2=0,
                scored_operating_point=False)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    outcome=main()
    args.output.write_bytes((json.dumps(outcome,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())
