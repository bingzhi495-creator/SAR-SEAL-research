"""Verify civil USACE lock occupancy against public IW acquisitions and NOAA availability."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import time
from zoneinfo import ZoneInfo

import requests
from shapely.geometry import Point, Polygon


HERE = Path(__file__).resolve().parent
COMMON = runpy.run_path(str(HERE.parent / "ballard_lock_operational_native_candidate" / "probe.py"))
READ = COMMON["read"]
CMR = COMMON["CMR"]
NOAA = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/"
LOCK_CATALOGUE = "https://services7.arcgis.com/n1YM8pTrFmm7L4hs/ArcGIS/rest/services/Locks/FeatureServer/0/query"
SITE_ZONES = {"GI-03": "America/Chicago", "GI-04": "America/Chicago", "CN-21": "America/New_York", "GI-13": "America/Chicago"}
RETAINED = {"GI-03": {"F160", "AC35"}, "GI-04": {"F160", "AC35"}, "CN-21": {"D3B4"}, "GI-13": set()}


def scoped_binary(url, cap, range_header=None):
    with requests.Session() as client:
        client.auth = lambda req: req
        headers = {"Accept-Encoding": "identity"}
        if range_header:
            headers["Range"] = range_header
        with client.get(url, stream=True, allow_redirects=False, timeout=(7, 16), headers=headers) as response:
            body = response.raw.read(cap + 1, decode_content=True)
            if len(body) > cap:
                raise ValueError("Response exceeds predeclared byte limit")
            return body, {"url": response.url, "status": response.status_code, "bytes": len(body),
                          "content_range": response.headers.get("Content-Range"), "sha256": sha256(body).hexdigest()}


def catalogue(cache):
    data, receipt = READ(LOCK_CATALOGUE, {"where": "1=1", "outFields": "PMSNAME,RIVERCD,LOCKCD,CHMBCD",
                           "returnGeometry": "true", "outSR": 4326, "resultRecordCount": 1000, "f": "json"})
    assert not data.get("exceededTransferLimit")
    fn = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))["registry"]
    radar = fn(cache)
    items = []
    for feat in data["features"]:
        attr = feat["attributes"]
        name = f'{attr["RIVERCD"]}-{attr["LOCKCD"]}'
        p = Point(feat["geometry"]["x"], feat["geometry"]["y"])
        items.append((name, attr["PMSNAME"], p))
    possible = sum(poly.buffer(.003).covers(point) for poly in radar.values() for _, _, point in items)
    sites = {key: (title, point) for key, title, point in items if key in SITE_ZONES}
    if len(sites) != len(SITE_ZONES):
        raise ValueError("Official lock catalogue did not return the four selected lock structures")
    return sites, {"USACE_geohub": receipt, "nationwide_official_lock_features": len(items),
                   "ordinary_public_native_mothers": len(radar), "pair_tests": len(items) * len(radar),
                   "pairs_intersecting_with_0_003_degree_buffer": possible}


def source_lockage(key):
    river, lock = key.split("-")
    for attempt in range(3):
        d, current = READ(COMMON["CORPS"], {"in_lock": lock, "in_river": river})
        if isinstance(d, list):
            break
        if attempt == 2:
            raise ValueError(f"USACE {key} gave no event list after retries")
        time.sleep(22)
    mirror, archive = READ("https://lockwait.com/data/locks/" + key + ".json")
    zone = ZoneInfo(SITE_ZONES[key])
    events = []
    for row in d:
        if row["solDate"] and row["endOfLockage"]:
            date = lambda key: datetime.strptime(row[key], "%m/%d/%y %H:%M").replace(tzinfo=zone).astimezone(timezone.utc)
            events.append((date("solDate"), date("endOfLockage"), row))
    return events, {"official_query": current, "official_usable_interval_rows": len(events),
                    "official_response_rows": len(d), "first_start_and_last_end_utc": [min(r[0] for r in events).isoformat(), max(r[1] for r in events).isoformat()],
                    "mirror_query": archive, "mirror_same_upstream_total_rows": len(mirror["lockageRows"]),
                    "mirror_first_last_displayed_local_clock": [mirror["first"], mirror["last"]]}


def burst(point, raw):
    start, stop = COMMON["bounds"](raw)
    take = raw["producer_granule_id"].split("_")[-2]
    site = f"{point.x:.6f},{point.y:.6f}"
    data, receipt = READ(CMR + "granules.umm_json", {
        "collection_concept_id": "C2709161906-ASF", "point": site, "temporal": f"{start.isoformat()},{stop.isoformat()}", "page_size": 40})
    assert data["hits"] == len(data["items"])
    matches = {}
    for val in data["items"]:
        m = val["umm"]
        if f"_{take}_" not in m["InputGranules"][0]:
            continue
        pf, = m["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        poly = Polygon([(v["Longitude"], v["Latitude"]) for v in pf["Boundary"]["Points"]])
        if poly.covers(point):
            a = {x["Name"]: x["Values"][0] for x in m["AdditionalAttributes"]}
            t = m["TemporalExtent"]["RangeDateTime"]
            matches[a["POLARIZATION"]] = {"cmr_id": val["meta"]["concept-id"], "physical_burst": a["BURST_ID_FULL"],
                                             "utc": [t["BeginningDateTime"], t["EndingDateTime"]]}
    assert set(matches) == {"VV", "VH"} and matches["VH"]["physical_burst"] == matches["VV"]["physical_burst"]
    return matches, receipt


def site_join(job):
    key, (site_name, point) = job
    events, m = source_lockage(key)
    docs, receipt = READ(CMR + "granules.json", {"provider": "ASF", "point": f"{point.x:.6f},{point.y:.6f}",
        "temporal": "2026-09-04T00:00:00Z,2026-12-05T23:59:59Z", "page_size": 150,
        "options[producer_granule_id][pattern]": "true", "producer_granule_id": "S1?_IW_RAW*"})
    assert len(docs["feed"]["entry"]) == int(receipt["cmr_hits"])
    products = [row for row in docs["feed"]["entry"] if row["title"].endswith("-RAW")]
    overlapping = []
    test_plans = {}
    for raw in products:
        name = raw["producer_granule_id"]
        matching = [(start, stop, row) for start, stop, row in events if start <= COMMON["bounds"](raw)[0] and COMMON["bounds"](raw)[1] <= stop]
        if not matching:
            continue
        suffix = name[-4:]
        found = []
        for start, stop, row in matching:
            found.append({"utc": [start.isoformat(), stop.isoformat()], "barges_field": row["numBarges"],
                          "recreational_group": row["vesselName"] == "RECREATIONAL VESSEL"})
        item = {"raw_product": name, "asf_raw_id": raw["id"], "asf_raw_utc": [t.isoformat() for t in COMMON["bounds"](raw)],
                "independent_official_lock_intervals": found}
        if suffix in RETAINED[key]:
            rows, burst_receipt = burst(point, raw)
            times = [COMMON["timestamp"](x) for x in rows["VH"]["utc"]]
            assert any(a <= times[0] <= times[1] <= b for a, b, _ in matching)
            item.update({"same_datatake_focused_burst": rows, "burst_query": burst_receipt})
            test_plans[suffix] = next(z["href"] for z in raw["links"] if z["href"].startswith("https://datapool.asf.alaska.edu/RAW/") and z["href"].endswith(".zip"))
        overlapping.append(item)
    return {"name": site_name, "footprint_catalogue": receipt, "science_products_at_lock": len(products),
            "matched_live_official_lockages": overlapping, **m}, test_plans


def noaa_coverage():
    doc, source = scoped_binary(NOAA + "index.html", 80_000)
    days = sorted(set(x.decode() for x in re.findall(rb"ais-(2026-\d{2}-\d{2})\.csv\.zst", doc)))
    checks = {}
    for day in [days[-1], "2026-11-14", "2026-11-26", "2026-11-29"]:
        body, receipt = scoped_binary(NOAA + f"ais-{day}.csv.zst", 4096, "bytes=0-127")
        checks[day] = receipt | {"zstd_signature": body.startswith(b"\x28\xb5\x2f\xfd")}
    return {"daily_catalogue": source, "listed_days": len(days), "first_last_listed_day_utc": [days[0], days[-1]],
            "november_target_day_presence_and_june_binary_positive_control": checks}


def anonymous_asf(url):
    for attempt in range(3):
        try:
            return COMMON["band"](url)
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def audit(cache):
    sites, source = catalogue(cache)
    probes = {name: site_join((name, details)) for name, details in sites.items()}
    plans = {k: v for _, site in probes.values() for k, v in site.items()}
    checks = {key: anonymous_asf(url) for key, url in plans.items()}
    return {"nationwide_ordinary_candidate_screen": source, "independent_ship_lock_sources": {k: v[0] for k, v in probes.items()},
            "anonymous_asf_S1D_zip_range_checks": checks, "NOAA_daily_AIS": noaa_coverage(),
            "individual_data_saved": False, "native_L0_payload_verified": False,
            "independent_full_scene_score": None, "new_scored_area_km2": 0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("public_catalogue_cache", type=Path)
    cli.add_argument("receipt", type=Path)
    args = cli.parse_args()
    args.receipt.write_text(json.dumps(audit(args.public_catalogue_cache), indent=2) + "\n", encoding="utf-8")
