"""Replay bounded public radar/reference checks for the Sentinel-1 D14F pass."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
import zstandard
from shapely.geometry import Point, Polygon, shape
from shapely.validation import make_valid

HF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
ZARR = "s1b-iw-raw-s-vh-20210730t163839-20210730t163912-028026-0357e5.zarr"
RAW = "S1B_IW_RAW__0SDV_20210730T163839_20210730T163912_028026_0357E5_D14F"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
ICE = "https://ocean.ices.dk/api/Download/"
IHO = "https://q81rej0j12.execute-api.us-east-1.amazonaws.com/count"
WATERWAY = "https://kystdatahuset.kystverket.no/ws/api/voyage/between/"
DAY = "2021-07-30"
CORNERS = [(15.5663, 65.7388), (10.2705, 65.3463), (11.3565, 63.4286), (16.2958, 63.8)]
FOOTPRINT = Polygon(CORNERS)
RECT = {"longitudeWest": 10.2705, "longitudeEast": 16.2958, "latitudeSouth": 63.4286, "latitudeNorth": 65.7388}
GPS = datetime(1980, 1, 6, tzinfo=timezone.utc)


class PublicSession(requests.Session):
    def __init__(self):
        super().__init__()
        self.auth = lambda req: req

    def rebuild_auth(self, req, response):
        req.headers.pop("Authorization", None)


def fetch(url, cap, *, params=None, body=None, span=None, direct=False):
    with PublicSession() as session:
        if direct:
            session.trust_env = False
        headers = {"Accept-Encoding": "identity"}
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        method = "GET" if body is None else "POST"
        with session.request(method, url, params=params, json=body, headers=headers, stream=True,
                             timeout=(6, 24)) as response:
            response.raise_for_status()
            if span and (response.status_code != 206 or not re.fullmatch(
                    fr"bytes {span[0]}-{span[1]}/\d+", response.headers.get("Content-Range", ""))):
                raise ValueError("Source ignored or changed the exact requested range")
            data = response.raw.read(cap + 1, decode_content=True)
            if len(data) > cap or (span and len(data) != span[1] - span[0] + 1):
                raise ValueError("Response exceeded or violated its declared byte scope")
            return data, response.status_code


def data(url, cap=170_000, **request):
    payload, status = fetch(url, cap, **request)
    return json.loads(payload), {"status": status, "bytes": len(payload)}


def read_group(index):
    url = f"{HF}{ZARR}/burst_{index}/"
    prefix, status = fetch(url + "zarr.json?instrument_prefix=8192", 8192, span=(0, 8191))
    text = prefix.decode("ascii")
    position = text.index("{", text.index("[", text.index('"metadata"')))
    packet, _ = json.JSONDecoder().raw_decode(text, position)
    if packet["error_flag"] or not packet["sync_marker_valid"] or packet["signal_type_name"] != "echo":
        raise ValueError(f"Invalid starting packet in group {index}")
    manifest, _ = data(url + "echo/zarr.json", 4096)
    if manifest["data_type"] != "complex64" or manifest["shape"][1] != packet["samples_per_line"]:
        raise ValueError(f"Manifest does not match first packet in group {index}")
    measured = GPS + timedelta(seconds=packet["coarse_time"] - 18,
                               microseconds=1e6 * packet["fine_time"])
    last = measured + timedelta(seconds=(manifest["shape"][0] - 1) * packet["pri"])
    return {"index": index, "swath": f"IW{packet['swath_number'] - 9}", "shape": manifest["shape"],
            "chunk_shape": manifest["chunk_grid"]["configuration"]["chunk_shape"],
            "first_utc": measured.isoformat(), "last_model_utc": last.isoformat(),
            "pri_s": packet["pri"], "packet_range_bytes": len(prefix), "packet_http_status": status}


def time_of(s):
    mark = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return mark if mark.tzinfo else mark.replace(tzinfo=timezone.utc)


def cmr_records():
    raw, raw_http = data(CMR, 100_000, params={"provider": "ASF", "producer_granule_id": RAW, "page_size": 20})
    focused, focused_http = data(CMR, 1_000_000, params={"collection_concept_id": "C2709161906-ASF",
        "temporal": f"{DAY}T16:38:29Z,{DAY}T16:39:23Z", "page_size": 200})
    scene = raw["feed"]["entry"]
    rows = focused["feed"]["entry"]
    chosen = {}
    for row in rows:
        if "_VH_" not in row["title"]:
            continue
        links = [x.get("href", "") for x in row["links"]]
        allowed = [x for x in links if "sentinel1-burst.asf.alaska.edu/" in x and
                   "_028026_0357E5_" in x and x.endswith(".xml")]
        if not allowed:
            continue
        parent = allowed[0].split("/")[-4] + ".SAFE"
        identifier = row["title"].split("_")
        coords = np.fromstring(row["polygons"][0][0], sep=" ").reshape(-1, 2)
        chosen[parent, identifier[2], int(identifier[1])] = (row, make_valid(Polygon(coords[:, ::-1])))
    return scene, rows, chosen, raw_http, focused_http


def cdse_records(parent):
    result, transport = data(CDSE + "Bursts", 1_100_000,
                             params={"$filter": f"ParentProductName eq '{parent}'", "$top": 100})
    if result.get("@odata.nextLink"):
        raise ValueError(f"Unexpected pagination for focused parent {parent}")
    return result["value"], transport


def waveform(group):
    if group["chunk_shape"] != [64, 3000]:
        raise ValueError("Changed echo chunk manifest")
    url = f"{HF}{ZARR}/burst_0/echo/c/0/0"
    compressed, status = fetch(url, 350_000)
    decoded = zstandard.ZstdDecompressor().decompress(compressed, max_output_size=64 * 3000 * 8)
    echo = np.frombuffer(decoded, dtype="<c8").reshape(64, 3000)
    return {"url": url, "status": status, "encoded_bytes": len(compressed), "decoded_shape": list(echo.shape),
            "finite": int(np.isfinite(echo).sum()), "nonzero": int(np.count_nonzero(echo)),
            "magnitude_rms": float(np.sqrt(np.mean(np.abs(echo)**2))), "stored_samples": 0}


def radar():
    with ThreadPoolExecutor(9) as pool:
        pending = pool.submit(cmr_records)
        groups = list(pool.map(read_group, range(37)))
        scene, rows, wanted, raw_http, focused_http = pending.result()
        data_parents = dict(zip(sorted({key[0] for key in wanted}),
                                pool.map(cdse_records, sorted({key[0] for key in wanted}))))
    candidates = []
    for parent, (records, _) in data_parents.items():
        for burst in records:
            key = parent, burst["SwathIdentifier"], burst["BurstId"]
            if burst["PolarisationChannels"] != "VH" or key not in wanted or burst["DatatakeID"] != int("0357E5", 16):
                continue
            af, poly = wanted[key]
            eu = make_valid(shape(burst["GeoFootprint"]))
            iou = poly.intersection(eu).area / poly.union(eu).area
            if iou <= 0.999:
                raise ValueError("Focused polygons failed cross-catalog agreement")
            start, end = (time_of(burst["ContentDate"][key]) for key in ("Start", "End"))
            candidates.append((burst, af, poly, iou, start, end))
    matched = []
    for group in groups:
        first, last = map(time_of, (group["first_utc"], group["last_model_utc"]))
        options = {}
        for burst, af, poly, iou, start, end in candidates:
            overlap = (min(last, end) - max(first, start)).total_seconds()
            if burst["SwathIdentifier"] != group["swath"] or overlap <= 0:
                continue
            key = burst["BurstId"]
            candidate = {"raw_group": group["index"], "swath": group["swath"], "slc_burst_id": key,
                         "slc_name": af["title"], "slc_parent": burst["ParentProductName"],
                         "slc_first_utc": start.isoformat(), "slc_last_utc": end.isoformat(),
                         "overlap_s": overlap, "asf_cdse_geometry_iou": iou,
                         "slc_inside_raw_polygon_fraction": min(1.0, poly.intersection(FOOTPRINT).area / poly.area)}
            if key not in options or options[key]["overlap_s"] < overlap:
                options[key] = candidate
        matched.append({"group": group["index"], "candidate_count": len(options),
                        "unique_temporal_match": next(iter(options.values())) if len(options) == 1 else None})
    return {"source_l0_name": RAW, "source_zarr": ZARR, "official_raw_metadata": raw_http,
            "official_raw_records": [x["id"] for x in scene], "source_polygon_lonlat": CORNERS,
            "cmr_slc_metadata": focused_http, "cmr_near_window_records": len(rows),
            "cmr_same_take_vh_records": len(wanted),
            "cdse_parent_http": {k: v[1] for k, v in data_parents.items()},
            "cross_catalog_vh_records": len(candidates), "groups": groups, "matches": matched,
            "exact_echo_chunk": waveform(groups[0])}


def filter_portal(dataset, bounds, start, end):
    value, http = data(ICE + "GetStationList", 130_000, params={"pageSize": 20},
                       body=dict(bounds, dataset=dataset, dateFrom=start, dateTo=end))
    rows = next((v for v in value.values() if isinstance(v, list)), [])
    return dict(http, source_rows=value["count"], returned_rows=len(rows), pages=value["totalPages"])


def ices():
    by_platform = {}
    positive = None
    for code in ("58JH", "58J3"):
        rows, http = data(f"{ICE}GetStationListForAP/{code}/2021-07-27/2021-08-09")
        same_day = [x for x in rows if x["time"].startswith(DAY)]
        polygon = sum(FOOTPRINT.covers(Point(x["longitude"], x["latitude"])) for x in same_day)
        by_platform[code] = dict(http, source_rows=len(rows), same_day_rows=len(same_day),
                                 same_day_raw_polygon_rows=polygon,
                                 same_day_closest_time=(min((x["time"] for x in same_day),
                                     key=lambda t: abs((time_of(t) - time_of(f"{DAY}T16:38:56Z")).total_seconds()))
                                     if same_day else None))
        if rows and positive is None:
            positive = rows[len(rows)//2]
    datasets, dataset_http = data(ICE + "GetDatasets")
    center = time_of(positive["time"])
    control = {"longitudeWest": positive["longitude"] - 0.25, "longitudeEast": positive["longitude"] + 0.25,
               "latitudeSouth": positive["latitude"] - 0.25, "latitudeNorth": positive["latitude"] + 0.25}
    windows = {"overpass_plus_180s": (RECT, f"{DAY}T16:35:39Z", f"{DAY}T16:42:13Z"),
               "same_utc_day": (RECT, f"{DAY}T00:00:00Z", "2021-07-31T00:00:00Z"),
               "near_time_station_control": (control, (center-timedelta(minutes=30)).isoformat().replace("+00:00", "Z"),
                                             (center+timedelta(minutes=30)).isoformat().replace("+00:00", "Z"))}
    def run(job):
        code, key, args = job
        try:
            return code, key, filter_portal(code, *args)
        except (requests.RequestException, ValueError) as exc:
            return code, key, {"error": type(exc).__name__}
    jobs = [(x["code"], key, args) for x in datasets for key, args in windows.items()]
    by_dataset = {x["code"]: {} for x in datasets}
    with ThreadPoolExecutor(8) as pool:
        for code, key, info in pool.map(run, jobs):
            by_dataset[code][key] = info
    return {"platforms": by_platform, "dataset_inventory_http": dataset_http, "datasets": by_dataset}


def optical():
    w,s,e,n = FOOTPRINT.bounds
    coords = f"{w} {s},{e} {s},{e} {n},{w} {n},{w} {s}"
    dayfilter = f"ContentDate/Start gt {DAY}T00:00:00.000Z and ContentDate/Start lt 2021-07-31T00:00:00.000Z"
    a, a_http = data(CDSE + "Products", params={"$filter": "Collection/Name eq 'SENTINEL-2' and contains(Name,'MSIL2A') and "
          f"{dayfilter} and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({coords}))')",
          "$select": "Name,Id,ContentDate,GeoFootprint", "$top": 100})
    b, b_http = data("https://earth-search.aws.element84.com/v1/search", params={"collections": "landsat-c2-l2",
        "bbox": f"{w},{s},{e},{n}", "datetime": f"{DAY}T00:00:00Z/{DAY}T23:59:59Z", "limit": 85})
    following = [x["href"] for x in b["links"] if x["rel"] == "next"]
    last_page_records = None
    if following:
        page, _ = data(following[0])
        last_page_records = len(page["features"])
    return {"sentinel_2_l2a": dict(a_http, records=len(a["value"]), more=bool(a.get("@odata.nextLink")),
            latest_utc=max(x["ContentDate"]["Start"] for x in a["value"])),
            "landsat_c2_l2": dict(b_http, records=len(b["features"]), next_page_records=last_page_records,
                               latest_utc=max(x["properties"]["datetime"] for x in b["features"]))}


def safeseanet():
    result, http = data(WATERWAY + f"{DAY}T16:33:39Z/{DAY}T16:44:12Z")
    records = result["data"]
    keys = set().union(*(record.keys() for record in records)) if records else set()
    return dict(http, records=len(records), expected_times=sorted(keys & {"eta", "etd"}),
                coordinate_keys=sorted(keys & {"lat", "lon", "latitude", "longitude", "position"}),
                actual_time_keys=sorted(keys & {"ata", "atd", "arrival_time_actual", "departure_time_actual"}))


def iho_soundings():
    queries = {"whole_study_day": {"bbox": "10.2705,63.4286,16.2958,65.7388",
                                   "collection_date_start": "2021-07-30", "collection_date_end": "2021-07-31"},
               "documented_control": {"bbox": "5,60,6,61", "platforms": "Ramform Vanguard"}}
    result = {}
    with ThreadPoolExecutor(len(queries)) as pool:
        tasks = {name: pool.submit(data, IHO, 2048, params=query, direct=True) for name, query in queries.items()}
        for name, future in tasks.items():
            try:
                raw, http = future.result()
                result[name] = dict(http, source_rows=int(raw["count"]))
            except (ValueError, requests.RequestException) as exc:
                result[name] = {"error": type(exc).__name__}
    return result


def main():
    jobs = [radar, ices, optical, safeseanet, iho_soundings]
    with ThreadPoolExecutor(len(jobs)) as pool:
        results = {fn.__name__: pool.submit(fn) for fn in jobs}
        receipt = {}
        for key, result in results.items():
            try:
                receipt[key] = result.result()
            except Exception as exc:
                receipt[key] = {"error": type(exc).__name__, "detail": str(exc)}
    receipt["scope"] = "Anonymous public bounded checks. No saved raw waveform or individual reference rows."
    Path(__file__).with_name("receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps({k: ("error" not in v if isinstance(v, dict) else v) for k, v in receipt.items()}))


if __name__ == "__main__":
    main()
