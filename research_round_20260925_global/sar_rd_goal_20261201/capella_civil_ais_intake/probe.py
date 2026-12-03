"""Aggregate-only NOAA pairing check for fixed ordinary Capella products."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import StringIO
import json
from pathlib import Path
import sys
from urllib.parse import quote

import requests


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bounded_umbra_ais_intake"))
from scan_coverage import aggregate, domain, shape, timestamp


BASE = "https://capella-open-data.s3.us-west-2.amazonaws.com"
PMEL = "https://data.pmel.noaa.gov/pmel/erddap/tabledap/AIS2024_AIS.csv"
PRODUCTS = {
    "Charleston": (
        "CAPELLA_C09_SS_CPHD_HH_20240905123433_20240905123450",
        "CAPELLA_C09_SS_CPHD_HH_20240906121911_20240906121927",
        "CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519",
        "CAPELLA_C09_SS_CPHD_HH_20240907120338_20240907120353",
        "CAPELLA_C10_SS_CPHD_HH_20240907123344_20240907123400",
        "CAPELLA_C10_SS_CPHD_HH_20240908122212_20240908122227",
        "CAPELLA_C14_SS_CPHD_HH_20240914132449_20240914132505",
    ),
    "Savannah": (
        "CAPELLA_C14_SS_CPHD_HH_20241001004845_20241001004900",
        "CAPELLA_C10_SS_CPHD_HH_20241002021116_20241002021130",
        "CAPELLA_C09_SS_CPHD_HH_20241004005327_20241004005341",
        "CAPELLA_C13_SS_CPHD_HH_20241005065729_20241005065743",
        "CAPELLA_C10_SS_CPHD_HH_20241008004154_20241008004208",
    ),
    "Tampa Bay region": ("CAPELLA_C13_SS_CPHD_HH_20241012050639_20241012050654",),
    "Boston": ("CAPELLA_C10_SS_CPHD_HH_20240927014213_20240927014227",),
    "New York region": (
        "CAPELLA_C09_SM_CPHD_HH_20241001001135_20241001001151",
        "CAPELLA_C13_SM_CPHD_HH_20241005051612_20241005051629",
        "CAPELLA_C10_SM_CPHD_HH_20241005215308_20241005215324",
        "CAPELLA_C10_SM_CPHD_HH_20241007212244_20241007212300",
    ),
}


def item_url(stem):
    date = stem.split("_")[-2][:8]
    year, month, day = date[:4], date[4:6], date[6:8]
    return (
        f"{BASE}/stac/capella-open-data-by-datetime/capella-open-data-{year}/"
        f"capella-open-data-{year}-{month}/capella-open-data-{year}-{month}-{day}/"
        f"{stem}/{stem}.json"
    )


def noaa_subset(session, geometry):
    start, end, west, south, east, north = domain(geometry)
    utc = lambda value: value.isoformat().replace("+00:00", "Z")
    query = (f"MMSI,time,Lat,Lon,VesselType&time>={utc(start)}&time<={utc(end)}"
             f"&Lat>={south:.7f}&Lat<={north:.7f}&Lon>={west:.7f}&Lon<={east:.7f}")
    with session.get(PMEL + "?" + quote(query, safe=",&=:-"), stream=True, timeout=(8, 22),
                     headers={"Accept-Encoding": "identity"}) as response:
        body = response.raw.read(800001)
        status = response.status_code
    if len(body) > 800000:
        raise ValueError("NOAA subset exceeds cap")
    if status == 404 and b"no matching results" in body.lower():
        return aggregate([], geometry), 0, len(body)
    if status != 200:
        raise ValueError(f"unexpected NOAA status {status}")
    values = csv.reader(StringIO(body.decode("utf-8")))
    if next(values) != ["MMSI", "time", "Lat", "Lon", "VesselType"]:
        raise ValueError("unexpected NOAA subset columns")
    next(values)
    rows = [(ship, timestamp(t), float(x), float(y), 0 if c in ("", "NaN") else int(float(c)))
            for ship, t, y, x, c in values]
    return aggregate(rows, geometry), len(rows), len(body)


def scene_coverage(case):
    port, stem = case
    url = item_url(stem)
    session = requests.Session()
    session.trust_env = False
    with session.get(url, stream=True, timeout=(6, 18),
                     headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        body = response.raw.read(70001)
    if len(body) > 70000:
        raise ValueError("STAC body exceeded cap")
    item = json.loads(body)
    properties = item["properties"]
    keys = ("start_datetime", "datetime", "end_datetime")
    clock = {key: properties[key] for key in keys}
    geometry = shape(item["geometry"])
    if not geometry.is_valid or not geometry.area:
        raise ValueError("invalid radar footprint")
    aim = (geometry, *(timestamp(clock[key]) for key in keys))
    counts, nrows, noaa_bytes = noaa_subset(requests.Session(), aim)
    asset = item["assets"]["HH"]["href"].replace(
        "capella-open-data.s3.amazonaws.com", "capella-open-data.s3.us-west-2.amazonaws.com"
    )
    with session.get(asset, headers={"Range": "bytes=0-4095", "Accept-Encoding": "identity"},
                     stream=True, timeout=(6, 18)) as response:
        extent = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not extent.startswith("bytes 0-4095/"):
            raise ValueError("publisher did not honor raw header range")
        header = response.raw.read(4097)
    if len(header) != 4096 or not header.startswith(b"CPHD/"):
        raise ValueError("unexpected CPHD file header")
    print(port, stem, nrows, counts, flush=True)
    return {"region": port, "product_id": stem, "stac": url, "cphd": asset,
            "stac_bytes": len(body), "clock": clock, "clock_basis": "publisher STAC nominal",
            "cphd_header_bytes": len(header), "cphd_http_range": extent,
            "cphd_version": header.splitlines()[0].decode(),
            "pmel_expanded_rows": nrows, "pmel_response_bytes": noaa_bytes,
            "civilian_unique_counts": counts}


def study_case(case):
    try:
        return scene_coverage(case)
    except (requests.RequestException, KeyError, ValueError) as exc:
        print(case, type(exc).__name__, flush=True)
        return {"region": case[0], "product_id": case[1], "stac": item_url(case[1]),
                "state": "transport_or_semantic_check_incomplete", "reason_type": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [(port, stem) for port, stems in PRODUCTS.items() for stem in stems]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(study_case, cases))
    result = {"PMEL": PMEL, "scope": "provider STAC footprint and nominal clock only",
              "search_center_padding_seconds": 180, "search_bbox_padding_degrees": 0.018,
              "ship_types_accepted": "30,31,32,52,60–89; conflicting types/positions excluded",
              "radar_scoring_performed": False, "scene_rows": results}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
