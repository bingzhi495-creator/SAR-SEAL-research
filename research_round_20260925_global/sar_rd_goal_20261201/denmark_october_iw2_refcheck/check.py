"""Audit October IW2 nominal Danish water and public AIS in memory."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
import importlib.util
import json
from math import cos, radians
from pathlib import Path
from zipfile import ZipFile

import requests
from shapely import make_valid
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union


GROUPS = range(3, 34, 3)
DAY = "2024-10-26"
PRODUCT = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
AIS = "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-10-26.zip"
LO, HI = b"05:08:05", b"05:09:45"
ROLES = ("cargo", "tanker", "passenger", "fishing", "tug", "towing", "sailing", "pleasure")
CAP = 160 * 1024**2
Q = {"collection_concept_id": "C2709161906-ASF",
     "temporal": "2024-10-26T05:08:35Z,2024-10-26T05:09:12Z",
     "bounding_box": "7,53,17,59", "page_size": 70,
     "granule_ur": "S1*IW2*VV*BURST", "options[granule_ur][pattern]": "true"}


def catalog(cache):
    archive = cache / "slc_bursts.json"
    if archive.is_file():
        entries = json.loads(archive.read_bytes())["feed"]["entry"]
        window = (x for x in entries if x.get("time_start", "").startswith(DAY))
        selected = [x for x in window if "_IW2_" in (x.get("producer_granule_id") or x.get("title", ""))
                    and "_VV_" in (x.get("producer_granule_id") or x.get("title", ""))]
        if len(selected) >= len(GROUPS):
            return selected
    last = None
    for use_proxy in (True, False, True):
        try:
            with requests.Session() as session:
                session.trust_env = use_proxy
                session.auth = lambda req: req
                with session.get(CMR, params=Q, timeout=(7, 12), stream=True) as r:
                    r.raise_for_status()
                    data = r.raw.read(350001, decode_content=True)
            break
        except requests.RequestException as exc:
            last = exc
    else:
        raise last
    if len(data) > 350000:
        raise ValueError("CMR metadata cap exceeded")
    return json.loads(data)["feed"]["entry"]


def packet_interpreter(parent):
    path = parent / "denmark_public_burst_geometry" / "rfinject_timing.py"
    spec = importlib.util.spec_from_file_location("rfinject_timing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_packet(module, group):
    uri = module.BASE + module.ASSETS["20241026"] + f"/burst_{group}/"
    echo, _ = module.get(uri + "echo/zarr.json")
    prefix, _ = module.get(uri + "zarr.json", (0, 8192))
    header = next(module.packet_windows(prefix.decode("ascii")))[2]
    array = json.loads(echo)
    expected = (11, [1548, 24072], "complex64")
    actual = (header["swath_number"], array["shape"], array["data_type"])
    if actual != expected:
        raise ValueError(f"Unexpected IW2 array metadata in group {group}")
    return module.utc(header), header["pri"], array, len(prefix) + len(echo)


def water_mask(cache):
    zones = json.loads((cache / "vliz.json").read_bytes())["features"]
    danish = unary_union([make_valid(shape(f["geometry"])) for f in zones
                          if "DNK" in (f["properties"].get("iso_ter1"),
                                       f["properties"].get("iso_sov1"))])
    if danish.is_empty:
        raise ValueError("Missing Danish zone geometry")
    ocean = json.loads((cache / "ocean.json").read_bytes())["features"]
    region = box(5, 53, 18, 60)
    sea = unary_union([make_valid(shape(f["geometry"])).intersection(region) for f in ocean])
    return danish.intersection(sea)


def footprints(entries, water, raws):
    results = {}
    for entry in entries:
        name = entry.get("producer_granule_id") or entry.get("title", "")
        if "_IW2_" not in name or "_VV_" not in name:
            continue
        listed = datetime.fromisoformat(entry["time_start"].replace("Z", "+00:00"))
        residual, group = min((abs((listed - row[0]).total_seconds()), g) for g, row in raws.items())
        if residual > .001:
            continue
        if group in results:
            raise ValueError("Ambiguous sub-swath directory match")
        first, pri, array, metadata_bytes = raws[group]
        length = array["shape"][0]
        coords = max(entry["polygons"][0], key=len).split()
        nominal = make_valid(Polygon(list(zip(map(float, coords[1::2]), map(float, coords[::2])))))
        coverage = nominal.intersection(water)
        km2 = coverage.area * 111.2**2 * cos(radians(coverage.centroid.y)) if coverage.area else 0.
        row = {"group": group, "cmr_id": entry["id"], "burst_id": name,
               "first_raw_packet_utc": first.isoformat(), "cmr_start_utc": listed.isoformat(),
               "absolute_offset_ms": round(1000 * residual, 6),
               "nominal_danish_water_approx_km2": round(km2, 6), "public_metadata_bytes": metadata_bytes,
               "array_shape": array["shape"], "array_chunks": array["chunk_grid"]["configuration"]["chunk_shape"]}
        results[group] = (coverage, first + timedelta(seconds=pri * (length - 1) / 2), row)
    if set(results) != set(GROUPS):
        raise ValueError("The public query failed to bind the 11 expected groups")
    return dict(sorted(results.items()))


def ais_counts(archive, support):
    water = unary_union([s[0] for s in support.values()])
    w, s, e, n = water.bounds
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    latest, carry, backwards = b"", b"", 0
    with archive.open("rb") as source:
        with ZipFile(source) as zipped:
            member, = zipped.infolist()
            with zipped.open(member) as payload:
                header = next(csv.reader([payload.readline().decode("utf-8-sig")]))
                columns = {label.strip().lstrip("#").strip(): i for i, label in enumerate(header)}
                while source.tell() < CAP and latest <= HI:
                    data = payload.read(8 << 20)
                    if not data:
                        break
                    lines = (carry + data).split(b"\n")
                    carry = lines.pop()
                    for line in lines:
                        if not line.startswith(b"26/10/2024 "):
                            continue
                        utc = line[11:19]
                        backwards += utc < latest
                        latest = max(latest, utc)
                        if not LO <= utc <= HI:
                            continue
                        x = next(csv.reader([line.decode("utf-8", errors="replace")]))
                        if len(x) != len(columns):
                            continue
                        try:
                            lon, lat = float(x[columns["Longitude"]]), float(x[columns["Latitude"]])
                        except ValueError:
                            continue
                        if not (w <= lon <= e and s <= lat <= n):
                            continue
                        role = x[columns["Ship type"]].strip().lower()
                        if not any(role == r or role.startswith(r + " ") for r in ROLES):
                            continue
                        key = x[columns["MMSI"]].strip()
                        if (x[columns["Type of mobile"]].strip().lower() not in ("class a", "class b")
                                or not key.isdecimal() or len(key) != 9):
                            continue
                        pt = Point(lon, lat)
                        at = datetime.fromisoformat(DAY + "T" + utc.decode() + "+00:00")
                        for group, (coverage, center, _) in support.items():
                            if abs((at - center).total_seconds()) <= 30 and coverage.covers(pt):
                                counts[group][key][at].add((lon, lat))
                received = source.tell()
    if latest <= HI or backwards:
        raise ValueError("Public AIS prefix does not provide the expected ordered UTC coverage")
    return counts, received, latest.decode(), backwards


def run(parent, cache, archive):
    interpreter = packet_interpreter(parent)
    with ThreadPoolExecutor(max_workers=8) as pool:
        directory = pool.submit(catalog, cache)
        regions = pool.submit(water_mask, cache)
        raws = dict(zip(GROUPS, pool.map(lambda g: raw_packet(interpreter, g), GROUPS)))
        support = footprints(directory.result(), regions.result(), raws)
    counts, compressed, last, backsteps = ais_counts(archive, support)
    for group, (_, center, row) in support.items():
        rx = counts[group]
        bracketed = sum(any(t < center for t in track) and any(t > center for t in track)
                        for track in rx.values())
        row.update(center_64_nominal_utc=center.isoformat(), nominal_distinct_civil_within_30s=len(rx),
                   nominal_distinct_civil_with_two_sided_30s_fixes=bracketed)
    return {"source_raw_product": PRODUCT, "cmr_query": CMR, "ais_source": AIS,
            "ais_local_zip_compressed_prefix_bytes": compressed, "ais_prefix_latest_hour_utc": last,
            "ais_prefix_timestamp_backsteps": backsteps,
            "raw_science_bytes_read": 0, "vessel_identifiers_or_coordinates_saved": False,
            "groups": [row for _, _, row in support.values()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuation_public", type=Path)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("ordinary_official_ais_zip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.continuation_public, args.ordinary_catalogue_cache, args.ordinary_official_ais_zip)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
