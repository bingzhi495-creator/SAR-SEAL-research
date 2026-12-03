"""Bounded Baltic RFInject group timing and official same-take SLC coverage."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from threading import Lock
from time import sleep
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from shapely import make_valid, segmentize, transform
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PRODUCT = "s1a-iw-raw-s-vv-20250724t045956-20250724t050028-060221-077bcd.zarr"
SOURCE = "S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996"
BUCKET = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
LISTING = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
POLAND = "https://geo.vliz.be/geoserver/MarineRegions/ows"
CMR_OPTIONS = {"collection_concept_id": "C2709161906-ASF", "temporal": "2025-07-24T04:59:50Z,2025-07-24T05:00:36Z",
               "page_size": 150, "bounding_box": "14,53,22,57"}
WFS_OPTIONS = {"service": "WFS", "version": "1.0.0", "request": "GetFeature", "typeName": "MarineRegions:eez",
               "outputFormat": "application/json", "CQL_FILTER": "mrgid=5687"}
PREFIX = 16_384
GROUP_ENDS = (0, 10, 19, 29, 33, 35)
END_WIDTHS = (16_384, 65_536, 131_072)
CAP = 6_000_000
FREQ = 37.53472224e6
DECIMATION = {8: 3 / 7, 9: 5 / 16, 11: 4 / 11}
SPEED_OF_LIGHT = 299792458.0
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
DOMAIN = box(14.0, 53.0, 22.0, 57.0)
PACKET = re.compile(r'\{\s*"packet_version_number"')
CLOSE = re.compile(r'\s*\],\s*"rfi_params"\s*:')
EXPECTED = ("rank", "pri", "swst", "tx_pulse_length", "range_decimation", "swath_number", "samples_per_line")


class Reader:
    def __init__(self):
        self.used = 0
        self.reserve = 0
        self.lock = Lock()

    def read(self, url, cap, *, span=None, params=None):
        with self.lock:
            if self.used + self.reserve + cap > CAP:
                raise OSError("Public metadata cap would be exceeded")
            self.reserve += cap
        received = 0
        try:
            headers = {"Accept-Encoding": "identity"}
            if span is not None:
                headers["Range"] = f"bytes={span[0]}-{span[1] - 1}"
            for _ in range(5):
                host = urlparse(url).hostname or ""
                if host not in ("huggingface.co", "cmr.earthdata.nasa.gov", "geo.vliz.be") and not (
                        host.startswith("cas-bridge.") and host.endswith(".hf.co")):
                    raise ValueError("Unknown public host")
                for attempt in range(3):
                    try:
                        response = requests.get(url, params=params, auth=lambda request: request, headers=headers,
                                                stream=True, allow_redirects=False, timeout=(7, 13))
                        break
                    except (requests.ConnectionError, requests.Timeout) as exc:
                        if attempt == 2:
                            raise OSError(f"{host} transport {type(exc).__name__}") from None
                        sleep(.25 * (attempt + 1))
                params = None
                with response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers["Location"])
                        continue
                    if span is None:
                        if response.status_code != 200:
                            raise OSError(f"{host} returned HTTP {response.status_code}")
                        total = None
                    else:
                        expected = f"bytes {span[0]}-{span[1] - 1}/"
                        value = response.headers.get("Content-Range", "")
                        if response.status_code != 206 or not value.startswith(expected):
                            raise OSError(f"{host} did not serve exact range (HTTP {response.status_code})")
                        total = int(value[len(expected):])
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) > cap:
                        raise OSError(f"{host} object exceeds the metadata cap")
                    body = response.raw.read(cap, decode_content=True)
                    received = len(body)
                    if span is not None and received != span[1] - span[0]:
                        raise OSError(f"{host} exact range was truncated")
                    if span is None and received >= cap:
                        raise OSError(f"{host} complete response exceeds the metadata cap")
                    return body, total
            raise OSError("Too many public redirects")
        finally:
            with self.lock:
                self.reserve -= cap
                self.used += received

    def json(self, url, cap, **kwargs):
        return json.loads(self.read(url, cap, **kwargs)[0])


def utc(packet):
    return GPS_EPOCH + timedelta(seconds=packet["coarse_time"] - 18,
                                 microseconds=packet["fine_time"] * 1e6)


def stamp(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def packet_json(text):
    decoder = json.JSONDecoder()
    for match in PACKET.finditer(text):
        try:
            packet, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        yield match.start(), end, packet


def get_group(reader, group):
    url = f"{BUCKET}{PRODUCT}/burst_{group}/"
    echo = reader.json(url + "echo/zarr.json", 4096)
    rows, cols = echo["shape"]
    if echo["data_type"] != "complex64" or echo["zarr_format"] != 3 or rows < 64:
        raise ValueError("Unexpected declaration of the clean complex array")
    lead, total = reader.read(url + "zarr.json", PREFIX, span=(0, PREFIX))
    packets = list(packet_json(lead.decode("ascii")))
    if len(packets) < 4:
        raise ValueError("No initial consecutive packet sample")
    first = packets[0][2]
    for i, (_, _, q) in enumerate(packets):
        if (q["pri_count"] != first["pri_count"] + i or not q["sync_marker_valid"]
                or q["signal_type_name"] != "echo" or q["error_flag"]
                or any(q[k] != first[k] for k in EXPECTED)):
            raise ValueError("Inconsistent raw starting packet sample")
    fs = 4 * FREQ * DECIMATION[first["range_decimation"]]
    if cols != first["samples_per_line"]:
        raise ValueError("Packet row length differs from the echo declaration")
    chirp_length = round(fs * first["tx_pulse_length"])
    origin = first["rank"] * first["pri"] + first["swst"]
    measured_end = utc(first) + timedelta(seconds=(rows - 1) * first["pri"])
    exact_end = False
    residual_us = None
    if group in GROUP_ENDS:
        offsets = [x[0] for x in packets]
        estimate = int(offsets[0] + rows * median(np.diff(offsets)))
        for width in END_WIDTHS:
            lo, hi = max(0, estimate - width), min(total, estimate + width)
            blob, agreed_total = reader.read(url + "zarr.json", hi - lo, span=(lo, hi))
            if agreed_total != total:
                raise ValueError("Source metadata changed size during exact-range checks")
            text = blob.decode("ascii")
            close = CLOSE.search(text)
            if close is None:
                continue
            tail = list(packet_json(text[:close.start()]))
            if not tail or text[tail[-1][1]:close.start()].strip():
                continue
            final = tail[-1][2]
            if (final["pri_count"] - first["pri_count"] != rows - 1
                    or any(final[k] != first[k] for k in EXPECTED)):
                raise ValueError("Last raw packet does not match the declared contiguous span")
            corrected = utc(final)
            residual_us = (corrected - measured_end).total_seconds() * 1e6
            measured_end = corrected
            exact_end = True
            break
        if not exact_end:
            raise ValueError(f"Could not independently locate the last packet of group {group}")
    return {"group": group, "swath": f"IW{first['swath_number'] - 9}", "shape": [rows, cols],
            "chunk_shape": echo["chunk_grid"]["configuration"]["chunk_shape"],
            "first_utc": utc(first).isoformat(), "last_utc": measured_end.isoformat(),
            "last_measured_header": exact_end, "last_minus_constant_pri_model_us": residual_us,
            "first_headers_checked": len(packets), "pri_seconds": first["pri"], "fast_time_hz": fs,
            "chirp_samples": chirp_length, "possible_range_bins": cols - chirp_length + 1,
            "uncalibrated_zero_lag_slant_m": SPEED_OF_LIGHT * origin / 2,
            "uncalibrated_last_lag_slant_m": SPEED_OF_LIGHT * (origin + (cols - chirp_length) / fs) / 2,
            "first_pri_count": first["pri_count"]}


def equal_area(xy):
    # Equal area cylindrical representation of the WGS84 ellipsoid.
    a = 6378137.0
    e2 = 6.6943799901413165e-3
    e = np.sqrt(e2)
    lon, lat = np.deg2rad(xy).T
    s = np.sin(lat)
    q = (1 - e2) * (s / (1 - e2 * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))
    return np.stack((a * lon, a * q / 2), axis=1)


def km2(poly):
    if poly.is_empty:
        return 0.0
    return round(float(transform(segmentize(poly, .01), equal_area).area / 1e6), 5)


def marine_polygon(ocean, bounds):
    pieces = [make_valid(shape(f["geometry"])).intersection(bounds) for f in ocean["features"]]
    return unary_union([piece for piece in pieces if not piece.is_empty])


def polygon(text):
    lat_lon = np.fromstring(text, sep=" ").reshape(-1, 2)
    return make_valid(Polygon(lat_lon[:, ::-1]))


def focused(reader):
    rows = reader.json(CMR, 550_000, params=CMR_OPTIONS)["feed"]["entry"]
    out = {}
    for row in rows:
        urls = [v.get("href", "") for v in row.get("links", []) if "sentinel1-burst.asf.alaska.edu/" in v.get("href", "")
                and "_060221_077BCD_" in v.get("href", "").upper() and v.get("href", "").endswith(".xml")]
        if not urls or "_VV_" not in row["title"]:
            continue
        geom = unary_union([polygon(text) for group in row["polygons"] for text in group])
        out[row["title"]] = {"id": row["title"], "parent": urls[0].split("/")[-4], "xml": urls[0],
                             "start": stamp(row["time_start"]), "stop": stamp(row["time_end"]),
                             "swath": row["title"].split("_")[2], "polygon": geom}
    if not out:
        raise ValueError("NASA CMR returned no same-take, same-polarization ASF SLC burst")
    return list(out.values())


def match(group, entries):
    first, last = stamp(group["first_utc"]), stamp(group["last_utc"])
    same = [r for r in entries if r["swath"] == group["swath"]]
    near = [r for r in same if abs((first - r["start"]).total_seconds()) <= .001001]
    if len(near) == 1:
        return near[0], "exact swath and start within 1.001 ms"
    candidates = [r for r in same if first >= r["start"] and last <= r["stop"]]
    if len(candidates) == 1:
        return candidates[0], "single containing interval, sensitivity only"
    return None, "ambiguous or outside catalog UTC"


def run(ocean_path, geometry_path, cache):
    reader = Reader()
    tree = reader.json(LISTING + PRODUCT + "?recursive=false&limit=1000", 25_000)
    groups = sorted(int(row["path"].split("/")[-1][6:]) for row in tree
                    if row["type"] == "directory" and row["path"].split("/")[-1].startswith("burst_"))
    if groups != list(range(36)):
        raise ValueError(f"Unexpected declared public groups: {groups}")
    failures = {}

    def measured(group):
        saved = cache / f"group_{group:02}.json" if cache is not None else None
        if saved is not None and saved.is_file():
            value = json.loads(saved.read_bytes())
            if value["group"] != group:
                raise ValueError("Wrong group in ordinary metadata cache")
            return group, value, None
        try:
            value = get_group(reader, group)
        except (OSError, requests.RequestException) as error:
            return group, None, type(error).__name__
        if saved is not None:
            saved.write_text(json.dumps(value, sort_keys=True), encoding="utf8")
        return group, value, None

    with ThreadPoolExecutor(6) as pool:
        expected = pool.submit(focused, reader)
        poland_fetch = pool.submit(reader.json, POLAND, 800_000, params=WFS_OPTIONS)
        data = []
        for idx, group, failure in pool.map(measured, groups):
            if failure:
                failures[str(idx)] = failure
                print(idx, failure, flush=True)
            else:
                print(idx, group["swath"], group["first_utc"], group["last_measured_header"], flush=True)
                data.append(group)
        entries = expected.result()
        poland = make_valid(shape(poland_fetch.result()["features"][0]["geometry"]))
    ocean_contents = ocean_path.read_bytes()
    ocean = marine_polygon(json.loads(ocean_contents), DOMAIN)
    primary = []
    with_partial = []
    exact_counts = {}
    matches = []
    for group in data:
        by_swath = group["swath"]
        exact_counts[by_swath] = max(exact_counts.get(by_swath, 0), group["shape"][0])
    for group in data:
        entry, basis = match(group, entries)
        group["catalog_match_basis"] = basis
        group["full_declared_pulse_count_for_swath"] = group["shape"][0] >= .95 * exact_counts[group["swath"]]
        if entry is None:
            continue
        marine = entry["polygon"].intersection(ocean)
        national = marine.intersection(poland)
        group.update(slc_burst=entry["id"], slc_parent=entry["parent"], slc_annotation_url=entry["xml"],
                     slc_utc=[entry["start"].isoformat(), entry["stop"].isoformat()],
                     first_minus_slc_start_ms=round(1e3 * (stamp(group["first_utc"]) - entry["start"]).total_seconds(), 6),
                     slc_bounds_wsen=list(entry["polygon"].bounds),
                     marine_polygon_km2=km2(marine), polish_marine_polygon_km2=km2(national))
        matches.append(entry["id"])
        with_partial.append(marine)
        if group["full_declared_pulse_count_for_swath"] and basis.startswith("exact"):
            primary.append(marine)
    if len(matches) != len(set(matches)):
        raise ValueError("Declared raw groups reuse the same SLC burst identifier")
    marine = unary_union(primary)
    wider = unary_union(with_partial)
    if geometry_path is not None:
        geometry_path.write_text(json.dumps({"type": "Feature", "geometry": mapping(marine),
                                            "properties": {"status": "nominal only"}}), encoding="utf8")
    return {"source": SOURCE, "rfinject_product": PRODUCT, "groups_declared": len(groups),
            "groups_with_verified_first_headers": len(data), "unverified_groups": failures,
            "groups_with_measured_end_headers": [g["group"] for g in data if g["last_measured_header"]],
            "scored_group_pulse_shape_counts": dict(Counter(str(g["shape"]) for g in data)),
            "exact_start_full_groups": len(primary), "groups_matched_including_partial": len(matches),
            "cmr_vv_candidates": len(entries), "public_metadata_received_bytes": reader.used,
            "natural_earth_ocean_source_sha256": sha256(ocean_contents).hexdigest(),
            "primary_nominal_marine_union_km2": km2(marine),
            "primary_nominal_polish_marine_union_km2": km2(marine.intersection(poland)),
            "nominal_marine_union_with_partial_km2": km2(wider),
            "nominal_polish_marine_union_with_partial_km2": km2(wider.intersection(poland)),
            "observed_complex_science_bytes_in_this_run": 0, "formal_confirmation_scored": False,
            "actual_measured_detection_area_km2": None, "groups": data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocean", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--cache", type=Path, help="Optional ordinary cache for successfully decoded packet metadata")
    args = parser.parse_args()
    if args.cache is not None:
        args.cache.mkdir(parents=True, exist_ok=True)
    result = run(args.ocean, args.geometry, args.cache)
    (HERE / "coverage.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    print({k: v for k, v in result.items() if k != "groups"}, flush=True)
