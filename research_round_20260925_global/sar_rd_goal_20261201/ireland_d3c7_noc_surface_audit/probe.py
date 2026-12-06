"""Check geotimed observations from three public NOC vehicles at a Sentinel-1 pass."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from urllib.parse import quote

import requests
from shapely.geometry import Point, Polygon

HERE = Path(__file__).resolve().parent
SOURCE = "https://linkedsystems.uk/erddap/"
NAMES = ("ALR_4_649_R", "ALR_6_650_R", "Eltanin_660_R")
WHOLE_NETCDF_CAP = {"ALR_4_649_R": 4_532_008, "ALR_6_650_R": 1_763_368}
RAW = "S1A_IW_RAW__0SDV_20240713T182326_20240713T182358_054746_06AA71_D3C7"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
START = "2024-07-13T18:23:26.092Z"
STOP = "2024-07-13T18:23:58.491Z"


def get(url, cap, params=None):
    with requests.get(url, params=params, auth=lambda r: r, allow_redirects=False,
                      stream=True, timeout=(8, 20)) as response:
        assert response.status_code in (200, 404)
        data = response.raw.read(cap+1, decode_content=True)
        assert len(data) <= cap
        return data, dict(url=response.url, http=response.status_code, bytes=len(data),
                          sha256=sha256(data).hexdigest())


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def footprint():
    blob, log = get(CMR, 20_000, {"provider": "ASF", "producer_granule_id": RAW})
    parent, = (r for r in json.loads(blob)["feed"]["entry"] if r["title"] == RAW+"-RAW")
    assert parent["id"] == "G3157867652-ASF"
    assert (parent["time_start"], parent["time_end"]) == (START, STOP)
    ring = [float(s) for s in parent["polygons"][0][0].split()]
    return Polygon(zip(ring[1::2], ring[::2])), log


def metadata(name):
    body, receipt = get(SOURCE+f"info/{name}/index.csv", 44_000)
    assert receipt["http"] == 200
    rows = list(csv.DictReader(StringIO(body.decode())))
    assert "Variable Name" in rows[0]
    variables = {r["Variable Name"] for r in rows if r["Row Type"] == "variable"}
    selected = [v for v in ("time", "latitude", "longitude", "PRES", "TIME_GPS",
                           "LATITUDE_GPS", "LONGITUDE_GPS") if v in variables]
    assert selected[:4] == ["time", "latitude", "longitude", "PRES"]
    glob = {r["Attribute Name"]: r["Value"] for r in rows if r["Variable Name"] == "NC_GLOBAL"}
    return selected, dict(receipt, published_time_coverage=[glob["time_coverage_start"],
                     glob["time_coverage_end"]], published_minimum_latitude=float(glob["geospatial_lat_min"]))


def as_float(value):
    try:
        return float(value or "nan")
    except ValueError:
        return math.nan


def point(row, lat, lon):
    y, x = as_float(row.get(lat)), as_float(row.get(lon))
    return Point(x, y) if -90 <= y <= 90 and -180 <= x <= 180 else None


def rows_for(name, fields, start, end):
    encoded = "&".join((",".join(fields), quote(f"time>={start}", safe=""),
                                         quote(f"time<={end}", safe="")))
    body, receipt = get(SOURCE+f"tabledap/{name}.csv?"+encoded, 500_000)
    if receipt["http"] == 404:
        return None, dict(receipt, explicit_empty_result=b"nRows = 0" in body)
    reader = csv.DictReader(StringIO(body.decode()))
    next(reader)  # Units row.
    return list(reader), receipt


def aggregate(rows, mask):
    if rows is None:
        return None
    geo = total_valid_gps = inside = gps_inside = shallow = shallow_inside = 0
    for row in rows:
        pos = point(row, "latitude", "longitude")
        gps = point(row, "LATITUDE_GPS", "LONGITUDE_GPS")
        is_inside = pos is not None and mask.covers(pos)
        geo += pos is not None
        inside += is_inside
        has_gps = gps is not None and row.get("TIME_GPS") not in (None, "", "NaN")
        total_valid_gps += has_gps
        gps_inside += has_gps and mask.covers(gps)
        near_surface = 0 <= as_float(row.get("PRES")) <= 0.5
        shallow += near_surface
        shallow_inside += is_inside and near_surface
    return dict(rows=len(rows), rows_with_valid_platform_coordinates=geo,
                platform_rows_inside_raw_nominal_footprint=inside,
                rows_with_independent_gps_fields_reported=total_valid_gps,
                gps_rows_inside_raw_nominal_footprint=gps_inside,
                rows_pressure_0_to_point5_dbar=shallow,
                inside_rows_pressure_0_to_point5_dbar=shallow_inside)


def mission(name, mask):
    fields, info = metadata(name)
    start, end = utc(START), utc(STOP)
    a = (start-timedelta(seconds=180)).isoformat().replace("+00:00", "Z")
    b = (end+timedelta(seconds=180)).isoformat().replace("+00:00", "Z")
    near, near_rec = rows_for(name, fields, a, b)
    day, day_rec = rows_for(name, fields, "2024-07-13T00:00:00Z", "2024-07-13T23:59:59Z")
    exact = [row for row in near if start <= utc(row["time"]) <= end] if near is not None else None
    return dict(dataset=name, metadata=info, source_fields=fields,
                near_window_utc=[a,b], near_window=aggregate(near,mask), exact_parent=aggregate(exact,mask),
                full_utc_day=aggregate(day,mask), near_receipt=near_rec, day_receipt=day_rec)


def optional_whole_netcdf():
    query = "tabledap/Public_OG1_Data_001.csv?name,url,size,fileType"
    body, log = get(SOURCE+query, 40_000)
    src = list(csv.DictReader(StringIO(body.decode())))
    entries = [row for row in src if row.get("fileType") == ".nc" and
               row["name"].removesuffix(".nc") in WHOLE_NETCDF_CAP]
    outputs = []
    for entry in entries:
        name = entry["name"].removesuffix(".nc")
        expected = WHOLE_NETCDF_CAP[name]
        assert entry["url"].startswith(SOURCE+"files/Public_OG1_Data_001/")
        science, receipt = get(entry["url"], expected)
        assert receipt["http"] == 200 and len(science) == expected
        assert science[:8] == bytes.fromhex("894844460d0a1a0a")
        outputs.append(dict(receipt, dataset=name, hdf5_magic_verified=True))
    assert len(outputs) == 2
    return dict(index=log, hdf5_whole_object_receipts=outputs)


def main(out, verify_hdf5):
    shape, cmr_log = footprint()
    with ThreadPoolExecutor(max_workers=4) as work:
        jobs = [work.submit(mission, name, shape) for name in NAMES]
        whole = work.submit(optional_whole_netcdf) if verify_hdf5 else None
        surveys = [f.result() for f in jobs]
        archive = whole.result() if whole else None
    result = dict(raw=RAW, raw_time_utc=[START,STOP], official_raw_receipt=cmr_log,
                  missions=surveys, actual_archives=archive, geometry_scope="CMR nominal footprint",
                  platform_type="Civil underwater research vehicles",
                  nearby_ship_identity_verified=False, full_water_truth=False,
                  radar_science_payload_read_bytes=0, gps_rows_retained=0)
    with out.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2,sort_keys=True,allow_nan=False)
        handle.write("\n")
    for x in surveys:
        print(x["dataset"], x["exact_parent"], x["near_window"], x["full_utc_day"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-hdf5", action="store_true")
    args = parser.parse_args()
    main(args.output, args.verify_hdf5)

