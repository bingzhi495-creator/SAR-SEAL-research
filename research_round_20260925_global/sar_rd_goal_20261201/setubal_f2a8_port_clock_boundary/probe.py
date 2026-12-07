"""Audit independent Setubal port clocks and actual F2A8 raw support."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from types import FunctionType

import requests

HERE = Path(__file__).resolve().parent
if sys.argv[1:] != ["--decode-stdin"]:
    RAW = runpy.run_path(str(HERE.parent / "manche_cab1_timestamp_reference" / "probe.py"))
    SOURCE = runpy.run_path(str(HERE.parent / "manche_cab1_independent_exposure" / "check.py"))
BASE = "https://portodesetubal.pt"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
NOAA = ("https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/nrt/daily/2020/05/"
        "icoads3.0.2_daily_updated_d20200516_c20230801.nc")
DAY = "2020-05-16"
NAME = "S1B_IW_RAW__0SDV_20200516T063405_20200516T063437_021603_02902E_F2A8"
NEXT = "S1B_IW_RAW__0SDV_20200516T063430_20200516T063502_021603_02902E_3133"
ZARR = "s1b-iw-raw-s-vv-20200516t063405-20200516t063437-021603-02902e.zarr"
NEXT_ZARR = "s1b-iw-raw-s-{pol}-20200516t063430-20200516t063502-021603-02902e.zarr"
ADDRESS = ["harbor_administration", "inner_harbor", "ferry_channel", "Mitrena_dock"]
ANCHORS = [(-8.89305, 38.52173), (-8.895, 38.515), (-8.885, 38.506), (-8.788889, 38.475)]


def read_curl(url, max_size=165_000):
    output = subprocess.run(["curl.exe", "-sS", "--location", "--max-redirs", "3", "--max-time", "12",
                             "--max-filesize", str(max_size), "--write-out", "\n%{http_code}", url],
                            capture_output=True, check=True).stdout
    data, status = output.rsplit(b"\n", 1)
    assert len(data) <= max_size
    return data, dict(url=url, status=int(status), bytes=len(data), sha256=sha256(data).hexdigest())


def port(path):
    url = BASE + "/api/" + path
    body, proof = read_curl(url)
    assert proof["status"] == 200
    rows = json.loads(body)
    clocks = [row["noticeOfArrival"][k] for row in rows for k in ("eta", "etd")
              if row.get("noticeOfArrival", {}).get(k)]
    actuals = [row[k] for row in rows for k in ("ata", "reportingPointDatetime") if row.get(k)]
    return proof | {
        "rows": len(rows),
        "planned_clock_min_and_max": [min(clocks, default=None), max(clocks, default=None)],
        "actual_clock_min_and_max": [min(actuals, default=None), max(actuals, default=None)],
        "any_target_date_timestamps": sum(date.startswith(DAY) for date in clocks + actuals),
    }


def cmr_rows(params):
    payload, receipt = RAW["official_read"](CMR, 270_000, params)
    j = json.loads(payload)
    assert receipt["http"] == 200 and j["hits"] == len(j["items"])
    return j["items"], receipt


def with_geometry(e):
    from shapely.geometry import Polygon, Point
    m = e["umm"]
    points = m["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]["Boundary"]["Points"]
    poly = Polygon([(x["Longitude"], x["Latitude"]) for x in points])
    extent = m["TemporalExtent"]["RangeDateTime"]
    return {"id": e["meta"]["concept-id"], "name": m["GranuleUR"], "clock": [extent["BeginningDateTime"], extent["EndingDateTime"]],
            "covered_anchors": [k for k, xy in zip(ADDRESS, ANCHORS, strict=True) if poly.covers(Point(*xy))]}


def focused():
    rows, receipt = cmr_rows({"collection_concept_id": "C2709161906-ASF",
                             "temporal": "2020-05-16T06:34:30Z,2020-05-16T06:34:43Z",
                             "bounding_box": "-9.15,38.3,-8.65,38.7", "page_size": 60})
    return receipt | {"focus": sorted(map(with_geometry, rows), key=lambda row: row["name"])}


def source_parent(name):
    rows, receipt = cmr_rows({"provider": "ASF", "producer_granule_id": name})
    clear, = [row for row in rows if row["umm"]["GranuleUR"] == name + "-RAW"]
    return receipt | {"parent": with_geometry(clear)}


def packet(path):
    url = RAW["PUBLIC"] + path + "/zarr.json"
    try:
        data, status = RAW["BoundedReader"]().read(url, size=8192)
    except ValueError as e:
        detail = re.fullmatch(r"Unverified explicit range, status (\d+)", str(e))
        if not detail:
            raise
        return dict(url=url, status=int(detail.group(1)), science_bytes=0)
    text = data.decode()
    token = re.search(r'\{\s*"packet_version_number"', text)
    head, _ = json.JSONDecoder().raw_decode(text[token.start():])
    return dict(url=url, status=status, bytes=len(data), sha256=sha256(data).hexdigest(),
                first_time=RAW["time_utc"](head).astimezone(timezone.utc).isoformat(),
                swath_number=head["swath_number"], samples_per_line=head["samples_per_line"])


def asf():
    url = "https://datapool.asf.alaska.edu/RAW/SB/" + NEXT + ".zip"
    with requests.get(url, headers={"Range": "bytes=0-1023"}, allow_redirects=False, stream=True,
                      auth=lambda r: r, timeout=(7, 12)) as reply:
        data = reply.raw.read(1025) if reply.status_code == 206 else b""
        assert len(data) <= 1024
        return dict(url=url, status=reply.status_code, returned_range=reply.headers.get("Content-Range"),
                    science_bytes=len(data), redirect_followed=False)


def rd():
    original = RAW["measured_window"]
    swaths = {10: "IW1", 11: "IW2", 12: "IW3"}
    m = FunctionType(original.__code__, original.__globals__ | {"ZARR": ZARR, "SWATHS": swaths})
    return m(33)


def noaa_decode(body, polygon):
    import h5py
    import numpy as np
    from shapely import contains_xy
    from shapely.geometry import Polygon
    geometry = Polygon(polygon)
    with h5py.File(BytesIO(body)) as data:
        lat, lon = data["lat"][:], (data["lon"][:] + 180) % 360 - 180
        day = np.array([b"".join(row) == b"20200516" for row in data["date"][:]])
        mask = day & contains_xy(geometry, lon, lat)
        return dict(archive_rows=len(lat), nominal_parent_polygon_platform_rows=int(mask.sum()),
                    nominal_parent_platform_codes=Counter(map(int, data["PT"][:][mask])))


def noaa_read(cache, hdf_python):
    registry = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))["registry"]
    polygon = list(registry(cache)[NAME].exterior.coords)
    body, proof = SOURCE["download"](NOAA, 4_700_000)
    assert len(body) == 4_607_675 and proof["sha256"] == "3b83c5df4fbbe43f4895a96e657e069eb37e8a825d9de8e3dd9bd15fd9e0f715"
    if hdf_python:
        meta = json.dumps(polygon).encode()
        data = len(meta).to_bytes(4, "little") + meta + body
        output = subprocess.run([str(hdf_python), "-B", __file__, "--decode-stdin"], input=data,
                                capture_output=True, check=True)
        stats = json.loads(output.stdout)
    else:
        stats = noaa_decode(body, polygon)
    return proof | stats


def audit(cache, hdf_python):
    with ThreadPoolExecutor(12) as pool:
        calls = {x: pool.submit(callback) for x, callback in (
            ("focused", focused), ("earlier_raw", partial(source_parent, NAME)),
            ("matching_raw_catalogue", partial(source_parent, NEXT)), ("asf_exact_archive", asf),
            ("nearby_group33_native_echo", rd), ("noaa_independent_daily_archive", partial(noaa_read, cache, hdf_python)),
        )}
        queries = ["arrival", "arrival?date=2020-05-16", "arrival?from=2020-05-16&to=2020-05-17",
                   "tabelapartidas", "tabelapartidas?date=2020-05-16", "tabelaemporto", "tabelaemporto?date=2020-05-16"]
        port_calls = {k: pool.submit(port, k) for k in queries}
        options = {k: NEXT_ZARR.format(pol=k.split("_")[0]) + "/burst_" + k.split("_")[1]
                   for k in ["vv_0", "vv_3", "vv_6", "vv_9", "vh_0"]}
        options |= {f"prior_{k}": ZARR + f"/burst_{k}" for k in (33, 34, 35, 36)}
        probes = {k: pool.submit(packet, path) for k, path in options.items()}
        result = {k: value.result() for k, value in calls.items()}
        result["port_movements"] = {k: value.result() for k, value in port_calls.items()}
        result["packet_probes"] = {k: value.result() for k, value in probes.items()}
    focus = result["focused"]["focus"]
    matched, = [x for x in focus if x["id"] == "G3028455738-ASF"]
    near, = [x for x in focus if x["id"] == "G3028456898-ASF"]
    parse = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))
    assert matched["covered_anchors"] == ADDRESS and not near["covered_anchors"]
    lag = (parse(matched["clock"][0]) - parse(result["earlier_raw"]["parent"]["clock"][1])).total_seconds()
    near_lag = (parse(result["packet_probes"]["prior_33"]["first_time"]) - parse(near["clock"][0])).total_seconds()
    assert lag > 0 and abs(near_lag) < 0.0001
    return result | {"focused_port_burst_minus_earlier_parent_stop_s": lag,
                     "upstream_group_33_clock_minus_focused_nonport_s": near_lag,
                     "new_formally_scored_area_km2": 0, "scoring_performed": False}


if __name__ == "__main__":
    if sys.argv[1:] == ["--decode-stdin"]:
        length = int.from_bytes(sys.stdin.buffer.read(4), "little")
        polygon = json.loads(sys.stdin.buffer.read(length))
        print(json.dumps(noaa_decode(sys.stdin.buffer.read(), polygon)))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("cache", type=Path)
        parser.add_argument("receipt", type=Path)
        parser.add_argument("--hdf-python", type=Path)
        args = parser.parse_args()
        args.receipt.write_text(json.dumps(audit(args.cache, args.hdf_python), indent=2) + "\n", encoding="utf-8")

