"""Join public Corps lock occupancy intervals to open Sentinel-1 IW catalogue times."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import requests
from shapely.geometry import Point, Polygon


CMR = "https://cmr.earthdata.nasa.gov/search/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CORPS = "https://ndc.ops.usace.army.mil/ords/lpms/json/traffic_report"
ARCHIVE = "https://lockwait.com/data/locks/WS-01.json"
HF = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"
DATATAKE = "0151E2"
UTC = timezone.utc
LOCAL = ZoneInfo("America/Los_Angeles")
INTERVAL = "2026-09-04T00:00:00Z,2026-12-04T23:59:59Z"
POINT = (-122.39764, 47.665718)
SITE = ",".join(map(str, POINT))
TARGET = ("7D1D", "42DC")
CAP = 700_000


def read_once(url, params=None):
    with requests.Session() as client:
        client.auth = lambda request: request
        with client.get(url, params=params, stream=True, allow_redirects=False, timeout=(7, 20),
                        headers={"Accept-Encoding": "identity"}) as response:
            body = bytearray()
            for chunk in response.iter_content(32_768):
                body.extend(chunk)
                if len(body) > CAP:
                    break
            if response.status_code != 200 or len(body) > CAP:
                raise RuntimeError(f"Public source {url} returned HTTP {response.status_code}, {len(body)} B")
            return json.loads(body), {
                "url": response.url, "bytes": len(body), "status": response.status_code,
                "sha256": sha256(body).hexdigest(), "cmr_hits": response.headers.get("CMR-Hits"),
            }


def read(url, params=None):
    for attempt in range(3):
        try:
            return read_once(url, params)
        except (requests.RequestException, json.JSONDecodeError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def band(url):
    allowed = {"datapool.asf.alaska.edu", "sentinel1.asf.alaska.edu"}
    hops = []
    with requests.Session() as client:
        client.auth = lambda request: request
        for _ in range(3):
            with client.get(url, stream=True, allow_redirects=False, timeout=(7, 16),
                            headers={"Range": "bytes=0-4095", "Accept-Encoding": "identity"}) as response:
                body = response.raw.read(4096, decode_content=True)
                hop = {
                    "host": urlsplit(url).hostname, "status": response.status_code, "bytes": len(body),
                    "sha256": sha256(body).hexdigest(), "content_range": response.headers.get("Content-Range"),
                    "ZIP_signature": body.startswith(b"PK\x03\x04"),
                }
                hops.append(hop)
                if not response.is_redirect:
                    break
                url = urljoin(url, response.headers["Location"])
                hop["redirect_host"] = urlsplit(url).hostname
                if hop["redirect_host"] not in allowed:
                    break
    return hops


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def bounds(row):
    return tuple(timestamp(row[k]) for k in ("time_start", "time_end"))


def lock_clock(text):
    return datetime.strptime(text, "%m/%d/%y %H:%M").replace(tzinfo=LOCAL).astimezone(UTC)


def lock_data():
    official, current_receipt = read(CORPS, {"in_lock": "01", "in_river": "WS"})
    archive, archive_receipt = read(ARCHIVE)
    if (str(archive["lon"]), str(archive["lat"])) == ("0", "0") or abs(archive["lon"] - POINT[0]) > 0.0001 or abs(archive["lat"] - POINT[1]) > 0.0001:
        raise ValueError("Lock reference point does not match public archive metadata")
    current = [(lock_clock(row["solDate"]), lock_clock(row["endOfLockage"]), row) for row in official if row["solDate"] and row["endOfLockage"]]
    paired = []
    for sample in archive["lockageRows"]:
        row = dict(zip(archive["lockageFields"], sample))
        if any(row[key] is None for key in ("arr", "wait", "proc")):
            continue
        try:
            start = datetime.fromisoformat(row["arr"]).replace(tzinfo=LOCAL).astimezone(UTC) + timedelta(minutes=int(row["wait"]))
            end = start + timedelta(minutes=int(row["proc"]))
        except (ValueError, TypeError):
            continue
        if start <= end:
            paired.append((start, end, row))
    return current, paired, {
        "official_LPMS_response": current_receipt, "official_report_rows": len(official), "official_rows_with_start_and_end": len(current),
        "official_recorded_recreational_group_rows": sum(row["vesselName"] == "RECREATIONAL VESSEL" for row in official),
        "official_clock_tags": sorted(set(row["timezone"] for row in official)),
        "official_first_start_Last_end_utc": [min(item[0] for item in current).isoformat(), max(item[1] for item in current).isoformat()],
        "mirror_response": archive_receipt, "mirror_archive_report_rows": len(archive["lockageRows"]),
        "mirror_parsed_start_end_rows": len(paired), "mirror_derived_from_LPMS": True,
    }


def valid_footprint(row):
    nums = list(map(float, row["polygons"][0][0].split()))
    return Polygon(zip(nums[1::2], nums[::2])).covers(Point(POINT))


def radar_data():
    raw, raw_receipt = read(CMR + "granules.json", {
        "provider": "ASF", "point": SITE, "temporal": INTERVAL, "page_size": 150,
        "options[producer_granule_id][pattern]": "true", "producer_granule_id": "S1?_IW_RAW*",
    })
    if len(raw["feed"]["entry"]) != int(raw_receipt["cmr_hits"]):
        raise ValueError("Incomplete ASF RAW catalogue response")
    science = {row["producer_granule_id"]: row for row in raw["feed"]["entry"] if row["title"].endswith("-RAW") and valid_footprint(row)}
    chosen = {name[-4:]: row for name, row in science.items() if f"_{DATATAKE}_" in name and name[-4:] in TARGET}
    burst, burst_receipt = read(CMR + "granules.umm_json", {
        "collection_concept_id": "C2709161906-ASF", "point": SITE,
        "temporal": "2026-11-30T02:00:50Z,2026-11-30T02:02:10Z", "page_size": 40,
    })
    if burst["hits"] != len(burst["items"]):
        raise ValueError("Incomplete ASF burst response")
    pols = {}
    for item in burst["items"]:
        m = item["umm"]
        if f"_{DATATAKE}_" not in m["InputGranules"][0]:
            continue
        points, = m["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        p = Polygon([(v["Longitude"], v["Latitude"]) for v in points["Boundary"]["Points"]])
        attrs = {v["Name"]: v["Values"][0] for v in m["AdditionalAttributes"]}
        if p.covers(Point(POINT)):
            clock = m["TemporalExtent"]["RangeDateTime"]
            pols[attrs["POLARIZATION"]] = {
                "id": item["meta"]["concept-id"], "slc_parent": m["InputGranules"][0],
                "burst_id": attrs["BURST_ID_FULL"], "utc": [clock[k] for k in ("BeginningDateTime", "EndingDateTime")],
            }
    if set(chosen) != set(TARGET) or set(pols) != {"VH", "VV"} or pols["VH"]["burst_id"] != pols["VV"]["burst_id"]:
        raise ValueError("Unexpected geometry, science records, or polarization grouping")
    cds, cdse_r = read(CDSE, {
        "$select": "Id,Name,ContentDate", "$filter": "startswith(Name,'S1C_IW_RAW__0SDV_20261130T0201') and contains(Name,'0151E2')", "$top": 10,
    })
    match = {row["Name"].removesuffix(".SAFE")[-4:]: (row["Id"], row["ContentDate"]) for row in cds["value"]}
    if set(match) != set(TARGET):
        raise ValueError("ASF and CDSE did not list the same two products")
    return science, chosen, pols, match, {"asf_raw_catalogue": raw_receipt, "asf_burst_catalogue": burst_receipt, "cdse_catalogue": cdse_r}


def containing(events, interval):
    return [row for a, b, row in events if a <= interval[0] and interval[1] <= b]


def admission():
    with ThreadPoolExecutor(max_workers=2) as pool:
        marine = pool.submit(lock_data)
        radar = pool.submit(radar_data)
        official, archive, lock_receipts = marine.result()
        science, chosen, pols, cdse, radar_receipts = radar.result()
    pairs = {}
    for suffix, row in chosen.items():
        timed = containing(official, bounds(row))
        mirrored = containing(archive, bounds(row))
        uid, clock = cdse[suffix]
        pairs[suffix] = {
            "name": row["producer_granule_id"], "asf_id": row["id"], "cdse_id": uid, "cdse_clock_utc": clock,
            "asf_clock_utc": [t.isoformat() for t in bounds(row)],
            "official_lock_rows_covering_full_RAW_interval_count": len(timed),
            "mirror_rows_covering_full_RAW_interval_count": len(mirrored),
        }
    window = tuple(map(timestamp, pols["VH"]["utc"]))
    selected, = containing(official, window)
    positive = {
        "official_start_end_utc": [lock_clock(selected[key]).isoformat() for key in ("solDate", "endOfLockage")],
        "usace_number_of_barges_field": selected["numBarges"], "usace_number_processed_field": selected["numberProcessed"],
        "recreational_aggregate_group": selected["vesselName"] == "RECREATIONAL VESSEL",
        "unique_official_rows_covering_burst": 1, "mirror_rows_covering_burst": len(containing(archive, window)),
    }
    newest = "s1c-iw-raw-s-{pol}-20261130t020110-20261130t020143-010560-0151e2.zarr"
    with ThreadPoolExecutor(max_workers=5) as pool:
        native = {}
        for name, row in chosen.items():
            source = next(x["href"] for x in row["links"] if x.get("href", "").startswith("https://datapool.asf.alaska.edu/RAW/") and x["href"].endswith(".zip"))
            native["asf_" + name] = pool.submit(band, source)
        native["cdse_7D1D"] = pool.submit(band, "https://download.dataspace.copernicus.eu/odata/v1/Products(" + cdse["7D1D"][0] + ")/$value")
        for pol in ("vh", "vv"):
            native["rfinject_" + pol] = pool.submit(read, HF + newest.format(pol=pol))
        access = {}
        for provider, future in native.items():
            result = future.result()
            if provider.startswith("rfinject_"):
                data, receipt = result
                result = {"assets_returned_in_named_tree": len(data), "receipt": receipt}
            access[provider] = result
    return {
        **lock_receipts, **radar_receipts, "point_search_interval_utc": INTERVAL,
        "that_point_unique_native_parent_ids": len(science),
        "that_point_unique_satellite_absolute_orbits": len({(n[:3], n.split("_")[-3]) for n in science}),
        "time_matched_products": pairs, "matched_focused_burst_polarizations": pols,
        "official_published_lock_occupancy": positive, "anonymous_raw_checks": access,
        "precise_vessel_position_measured": False, "VMS_or_AIS_input_used": False,
        "complete_scene_reference_admitted": False, "tested_raw_payload_qualified": False,
        "formal_scored_area_km2": 0, "independent_full_scene_score": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(admission(), indent=2) + "\n", encoding="utf-8")
