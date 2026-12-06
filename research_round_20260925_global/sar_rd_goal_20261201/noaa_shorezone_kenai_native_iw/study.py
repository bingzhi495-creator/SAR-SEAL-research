
"""Check ShoreZone video clocks against open Sentinel-1 IW RAW product directories."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy

import requests
from shapely.geometry import box


NOAA = "https://alaskafisheries.noaa.gov/arcgis/rest/services/ShoreZone/MapServer/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
NORTH_PACIFIC = (-180, 41.9, -121, 73)
F690_AREA = "-125.5,59.22,-120.03,61.63"
F690_NAME = "S1B_IW_RAW__0SDV_20210623T143348_20210623T143421_027485_034819_F690"
WINDOW = "DATE_TIME >= timestamp '2021-06-23 14:30:48' AND DATE_TIME <= timestamp '2021-06-23 14:37:21'"
DATE_TEST = "DATE_TIME >= timestamp '2022-01-01 00:00:00' AND DATE_TIME <= timestamp '2022-12-31 23:59:59'"
KENAI_BOUNDS = (-152, 58.8, -149, 60.3)
WKT = "POLYGON((-152 58.8,-149 58.8,-149 60.3,-152 60.3,-152 58.8))"
MAX_BYTES = 90_000


def catalogue_queries():
    stats = []
    for field, op, key in [
        ("DATE_TIME", "min", "start"), ("DATE_TIME", "max", "stop"),
        ("OBJECTID", "count", "n"),
        ("LON_DDEG", "min", "lon_min"), ("LON_DDEG", "max", "lon_max"),
        ("LAT_DDEG", "min", "lat_min"), ("LAT_DDEG", "max", "lat_max"),
    ]:
        stats.append({"statisticType": op, "onStatisticField": field, "outStatisticFieldName": key})
    area = dict(inSR="4326", geometry=F690_AREA,
                geometryType="esriGeometryEnvelope", spatialRel="esriSpatialRelIntersects")
    counts = dict(f="json", returnCountOnly="true", **area)
    probes = {
        f"{label}_{kind}": (f"{NOAA}{layer}/query", {**counts, "where": where})
        for label, layer in [("photo", 0), ("video", 2)]
        for kind, where in [("spatial", "1=1"), ("window", WINDOW)]
    }
    probes["year2022_sample"] = (NOAA + "2/query", {
        "f": "json", "where": DATE_TEST, "returnGeometry": "false",
        "outFields": "DATE_TIME,DateTime_str,State,VIDEOTAPE,LAT_DDEG,LON_DDEG",
        "resultRecordCount": "3", "orderByFields": "DATE_TIME",
    })
    probes["kenai_census"] = (NOAA + "2/query", {
        "f": "json", "where": "VIDEOTAPE LIKE 'sc22_kf_%'", "returnGeometry": "false",
        "outStatistics": json.dumps(stats, separators=(",", ":")),
        "groupByFieldsForStatistics": "VIDEOTAPE", "orderByFields": "VIDEOTAPE",
    })
    s1 = "Collection/Name eq 'SENTINEL-1'"
    probes["cdse_positive"] = (CDSE, {
        "$filter": f"{s1} and contains(Name,'{F690_NAME}')", "$count": "true", "$top": "2",
        "$select": "Id,Name,ContentDate",
    })
    region = f"{s1} and contains(Name,'_IW_RAW') and OData.CSC.Intersects(area=geography'SRID=4326;{WKT}')"
    for day in range(13, 19):
        start = f"2022-06-{day}T00:00:00Z"
        end = f"2022-06-{day + 1}T00:00:00Z"
        where = f"{region} and ContentDate/Start ge {start} and ContentDate/Start lt {end}"
        probes[f"cdse_target_{day}"] = (CDSE, {
            "$filter": where, "$count": "true", "$top": "100",
            "$select": "Id,Name,ContentDate,GeoFootprint",
        })
    probes["cdse_control_monthish"] = (CDSE, {
        "$filter": f"{region} and ContentDate/Start ge 2022-06-13T00:00:00Z and "
                   "ContentDate/Start lt 2022-07-14T00:00:00Z",
        "$count": "true", "$top": "4", "$select": "Id,Name,ContentDate",
    })
    return probes


def query(item):
    key, (url, params) = item
    for attempt in range(3):
        try:
            with requests.get(url, params=params, stream=True, auth=lambda req: req,
                              timeout=(5, 22)) as response:
                response.raise_for_status()
                body = response.raw.read(MAX_BYTES + 1, decode_content=True)
                status = response.status_code
            break
        except requests.RequestException:
            if attempt == 2:
                raise
    if len(body) > MAX_BYTES:
        raise ValueError("Catalogue query exceeds byte cap")
    return key, {"status": status, "bytes": len(body), "sha256": sha256(body).hexdigest(),
                 "value": json.loads(body)}


def summarize(checks, cache):
    dependency = runpy.run_path(str(Path(__file__).resolve().parent.parent
                                    / "sarfish_holdout_honduras_reference" / "probe.py"))
    registry = dependency["registry"](cache)
    broad = [name for name, geom in registry.items() if geom.intersects(box(*NORTH_PACIFIC))]
    if broad != [F690_NAME]:
        raise ValueError("Recheck the Northwest Pacific regional spatial screen")
    if len(checks) != len(catalogue_queries()):
        raise ValueError("Absent catalogue responses")
    if any(v["status"] != 200 or "error" in v["value"] for v in checks.values()):
        raise ValueError("Catalogue query failed")
    census = checks["kenai_census"]["value"]
    tapes = [row["attributes"] for row in census["features"]]
    a, b, c, d = KENAI_BOUNDS
    if (len(tapes) != 19 or census.get("exceededTransferLimit")
            or any(not (a < t["lon_min"] < t["lon_max"] < c
                        and b < t["lat_min"] < t["lat_max"] < d) for t in tapes)):
        raise ValueError("Tape summary is incomplete or outside declared radar search envelope")
    clock = lambda t: datetime.fromtimestamp(t / 1000, timezone.utc)
    day = lambda t: clock(t).date().isoformat()
    expected_dates = {f"2022-06-{i}" for i in range(13, 19)}
    if ({day(t["start"]) for t in tapes} != expected_dates
            or any(day(t["start"]) != day(t["stop"]) for t in tapes)):
        raise ValueError("A tape falls outside the six declared UTC days")
    sample = [x["attributes"] for x in checks["year2022_sample"]["value"]["features"]]
    if (len(sample) != 3 or any(clock(x["DATE_TIME"]).strftime("%Y%m%d%H%M%S") != x["DateTime_str"]
                                for x in sample)
            or any(j["DATE_TIME"] - i["DATE_TIME"] != 1000 for i, j in zip(sample, sample[1:]))):
        raise ValueError("The sequence does not verify the 1-Hz UTC test")
    # The actual locations in the 3-record control are used only for an in-memory check.
    if len({(x["LAT_DDEG"], x["LON_DDEG"]) for x in sample}) != 3:
        raise ValueError("Control has repeated coordinates")
    exact = [v["value"] for k, v in sorted(checks.items()) if k.startswith("cdse_target_")]
    if len(exact) != 6 or any(len(j["value"]) != j["@odata.count"] or j.get("@odata.nextLink") for j in exact):
        raise ValueError("Unprocessed official daily results")
    if (checks["cdse_control_monthish"]["value"]["@odata.count"] < 1
            or checks["cdse_positive"]["value"]["@odata.count"] != 1):
        raise ValueError("An official catalogue positive control failed")
    public_checks = dict(checks)
    public_checks["year2022_sample"] = {**checks["year2022_sample"],
        "value": {"utc": [clock(row["DATE_TIME"]).isoformat() for row in sample],
                  "distinct_positions": 3}}
    return {
        "checks": public_checks, "raw_registry_geometries": len(registry), "regional_raw_parent": broad,
        "north_pacific_screen_bounds": NORTH_PACIFIC,
        "expanded_f690_query_bounds": F690_AREA,
        "expanded_kenai_query_bounds": KENAI_BOUNDS,
        "kenai_positions": sum(t["n"] for t in tapes), "kenai_video_intervals": len(tapes),
        "kenai_utc_first": min(clock(t["start"]) for t in tapes).isoformat(),
        "kenai_utc_last": max(clock(t["stop"]) for t in tapes).isoformat(),
        "kenai_official_iw_raw_counts": [j["@odata.count"] for j in exact],
        "response_bytes_total": sum(v["bytes"] for v in checks.values()),
        "frames_or_native_echo_samples_read": 0, "new_independent_scoring_ship_instances": 0,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_public_catalogue_cache", type=Path)
    parser.add_argument("new_receipt", type=Path)
    parser.add_argument("--replay", type=Path, help="Replay already acquired ordinary catalogue response evidence")
    args = parser.parse_args()
    if args.replay is not None:
        checks = json.loads(args.replay.read_bytes())
    else:
        with ThreadPoolExecutor(5) as executor:
            checks = dict(executor.map(query, catalogue_queries().items()))
    result = summarize(checks, args.ordinary_public_catalogue_cache)
    args.new_receipt.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("kenai_positions", "kenai_official_iw_raw_counts",
                                            "response_bytes_total")}))

