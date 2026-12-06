"""Bounded public SPLASH and Sentinel-1 RAW archive eligibility check."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from subprocess import run as execute
from tempfile import TemporaryDirectory
import json
from pathlib import Path
import re

import requests

GULF = "-88.7,29.0"
GRIIDC = "https://data.griidc.org/api/files_dataset_submission/17165"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
WINDOWS = (
    ("41FA", "2017-04-22T23:50:00Z", "2017-04-22T23:57:00Z"),
    ("B6A3", "2017-04-27T23:57:00Z", "2017-04-28T00:05:00Z"),
)
FRAME = re.compile(r"WS_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d{3})-(?:Scanned-)?Surface-Roughness-Image\.nc")


def read(url, query=None, cap=280000, byte_range=False):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = "bytes=0-255"
    with requests.get(url, params=query, headers=headers, timeout=(7, 15),
                      auth=lambda request: request, stream=True) as response:
        body = response.raw.read(cap + 1, decode_content=True)
        proof = dict(status=response.status_code, bytes=len(body), sha256=sha256(body).hexdigest(),
                     status_chain=[r.status_code for r in response.history] + [response.status_code],
                     content_range=response.headers.get("Content-Range"))
    if len(body) > cap:
        raise ValueError("Declared read cap exceeded")
    return body, proof


def directory():
    body, proof = read(GRIIDC, {"path": "Haus_Lund_SPLASH_MR"})
    files = json.loads(body)
    name_to_file = []
    for file in files:
        match = FRAME.fullmatch(file["name"])
        if match:
            timestamp = datetime.fromisoformat(
                f"{match[1]}T{match[2]}:{match[3]}:{match[4]}.{match[5]}+00:00")
            name_to_file.append((timestamp, file))
    return name_to_file, dict(proof, file_count=len(files), named_frames=len(name_to_file))


def search(window, frames):
    suffix, low, high = window
    query = (f"Collection/Name eq 'SENTINEL-1' and contains(Name,'S1A_IW_RAW') and "
             f"ContentDate/Start ge {low} and ContentDate/Start le {high} and "
             "OData.CSC.Intersects(area=geography'SRID=4326;POINT(-88.7 29.0)')")
    body, cop = read(CDSE, {"$filter": query, "$select": "Id,Name,ContentDate,GeoFootprint,Footprint", "$top": 30})
    result, = [record for record in json.loads(body)["value"] if record["Name"].endswith(f"_{suffix}.SAFE")]
    begin, end = (datetime.fromisoformat(result["ContentDate"][name].replace("Z", "+00:00"))
                  for name in ("Start", "End"))
    raw, nasa = read(ASF, {"temporal": f"{low},{high}", "point": GULF, "provider": "ASF", "page_size": 20})
    granule, = [entry for entry in json.loads(raw)["items"]
                if entry["umm"]["GranuleUR"] == result["Name"].removesuffix(".SAFE") + "-RAW"]
    link, = [entry["URL"] for entry in granule["umm"]["RelatedUrls"] if entry["Type"] == "GET DATA"]
    header, readout = read(link, cap=256, byte_range=True)
    difference = lambda time: max((begin-time).total_seconds(), (time-end).total_seconds(), 0)
    ordered = sorted(frames, key=lambda row: (difference(row[0]), row[0]))
    time, item = ordered[0]
    return dict(product=result["Name"], acquisition=result["ContentDate"], nominal_footprint=result["GeoFootprint"],
                asf_id=granule["meta"]["concept-id"], public_source=link,
                cdse=cop, asf=nasa, raw_range=readout,
                raw_measured_prefix=header.startswith(b"PK") and readout["status"]==206,
                nearest_published_frame=dict(file_id=item["fileId"], name=item["name"],
                                             listed_bytes=item["size"], time=time.isoformat(),
                                             signed_seconds_to_start=round((time-begin).total_seconds(), 3),
                                             gap_to_interval_s=round(difference(time), 3)),
                matches_by_name_within_180_seconds=sum(difference(t)<=180 for t,_ in frames))


def frame_header(record):
    frame = record["nearest_published_frame"]
    name = frame["file_id"]
    cap = frame["listed_bytes"]
    if cap > 2_500_000:
        raise ValueError("Independent frame exceeds 2.5 MB limit")
    url = f"https://data.griidc.org/api/file/download/{name}"
    data, proof = read(url, cap=cap)
    if len(data) != cap or not data.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError("Wrong NetCDF payload")
    with TemporaryDirectory(prefix="splash_frame_header_") as folder:
        path = Path(folder) / "frame.nc"
        path.write_bytes(data)
        header = execute(["h5dump", "-H", str(path)], capture_output=True, text=True, check=True)
        embedded = execute(["h5dump", "-m", "%.12f", "-d", "/time", "-d", "/imageOriginPosition",
                            "-d", "/readMe", str(path)],
                           capture_output=True, text=True, check=True)
    variables = re.findall(r'DATASET "([^"]+)"', header.stdout)
    values = []
    for field in ("/time", "/imageOriginPosition"):
        fragments = embedded.stdout.split('DATASET "' + field + '"', 1)[1]
        chunk = fragments.split("DATA {", 1)[1].split("}", 1)[0]
        numbers = re.findall(r"\([-\d,]+\):\s*([^\n]+)", chunk)
        values.append([float(value) for line in numbers for value in line.rstrip(",").split(",")])
    time, location = values
    embedded_day, = time
    utc = datetime(2017, 1, 1, tzinfo=timezone.utc) + timedelta(days=embedded_day)
    start = datetime.fromisoformat(record["acquisition"]["Start"].replace("Z", "+00:00"))
    readme = embedded.stdout.split('DATASET "/readMe"', 1)[1]
    string = re.findall(r'\([-\d,]+\):\s*"([^"]+)"', readme)
    mention = " ".join(string).lower()
    return dict(source=url, wire=proof, variables=variables, embedded_time_year_days=embedded_day,
                embedded_time_utc=utc.isoformat(), embedded_seconds_to_satellite_start=(utc-start).total_seconds(),
                embedded_readme_has_averaging_note="averag" in mention,
                embedded_readme_has_duration_note=any(t in mention for t in ("second", "min", "period")),
                image_origin_inside_parent_swath=origin_admitted(record, location))


def origin_admitted(record, location):
    from shapely.geometry import Point, shape
    if len(location) != 2 or not (-180 <= location[0] <= 180 and -90 <= location[1] <= 90):
        raise ValueError("Expected two geographic origin components, ordered lon/lat")
    return bool(shape(record["nominal_footprint"]).covers(Point(*location)))


def run():
    frames, listing = directory()
    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(lambda window: search(window, frames), WINDOWS))
    with ThreadPoolExecutor(2) as pool:
        for record, verified in zip(records, pool.map(frame_header, records), strict=True):
            record["independent_frame"] = verified
    result = dict(archive_doi="https://doi.org/10.7266/C1G3B907", file_inventory=listing,
                  matched_catalogue_products=records, verified_ship_count=0,
                  verified_independent_water_area_km2=0, formal_confirmation_scored=False)
    path = Path(__file__).resolve().parent / "admission.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print([(r["product"][-9:], r["raw_range"]["status_chain"],
            r["nearest_published_frame"]["gap_to_interval_s"]) for r in records])


if __name__ == "__main__":
    run()
