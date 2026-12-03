"""Check SARFish held-out catalogue and public marine observations for an open Level-0 pass."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re
import struct
from urllib.parse import quote

import numpy as np
import requests
import shapely
from shapely.geometry import Polygon


HF_VERSION = "aa7bb6c451baa2da5d282e224d9ee4f5e95631f5"
GIT_VERSION = "bfef9694946d192ce7f66c5c5f97d5be364de02c"
HF = f"https://huggingface.co/api/datasets/ConnorLuckettDSTG/SARFish/tree/{HF_VERSION}"
AUTHOR_MAP = (f"https://raw.githubusercontent.com/DIUx-xView/SARFish/{GIT_VERSION}/reference/labels/"
              "xView3_SLC_GRD_correspondences.csv")
PRODUCT = re.compile(r"(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([A-F0-9]{6})")
HONDURAS = "20231120T114600"
IRELAND = "20240713T182326"
DAILY = ("https://www.ncei.noaa.gov/thredds/dodsC/international-comprehensive-ocean-atmosphere-"
         "dataset-icoads/daily/2023/11/icoads3.0.2_daily_updated_d20231120_c20231209.nc")
OSMC = "https://osmc.noaa.gov/erddap/tabledap/OSMC_flattened.csv"


def public(url, limit, allow_not_found=False):
    with requests.get(url, stream=True, auth=lambda z:z, timeout=(7, 20),
                      headers={"Accept-Encoding": "identity"}) as response:
        if not (allow_not_found and response.status_code == 404):
            response.raise_for_status()
        body = response.raw.read(limit + 1, decode_content=True)
        meta = dict(url=url, status=response.status_code, bytes=len(body), sha256=sha256(body).hexdigest(),
                    pagination=response.headers.get("Link"))
    if len(body) > limit:
        raise ValueError("Exceeded bounded public response size")
    return body, meta


def parse(name):
    match = PRODUCT.search(name)
    if match is None:
        raise ValueError("No official Sentinel-1 acquisition identifier")
    first, last, orbit, datatake = match.groups()
    return (name[:3], orbit, datatake), first, last


def utc(text):
    return datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def registry(cache):
    source = {k: Polygon(max(v["points"], key=len)) for p in sorted(cache.glob("cmr[0-9]*.json"))
              for k, v in json.loads(p.read_bytes()).items()}
    records = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
    extra, = [x for x in records if x["Name"].endswith("_C426.SAFE")]
    from shapely.geometry import shape
    source[extra["Name"]] = shape(extra["GeoFootprint"])
    if len(source) != 145 or any(not geom.is_valid for geom in source.values()):
        raise ValueError("Expected the 145 previously verified raw catalogue product geometries")
    return source


def compare_products(names, source):
    comparator = {name: parse(name) for name in names}
    radar = {name: parse(name) for name in source}
    pass_pairs = [(r, f) for r,(r_key,_,_) in radar.items() for f,(f_key,_,_) in comparator.items() if r_key == f_key]
    exact = [(r,f) for r,f in pass_pairs if radar[r][1] <= comparator[f][2] and comparator[f][1] <= radar[r][2]]
    return dict(same_satellite_orbit_datatake_pairs=len(pass_pairs), exact_time_overlap_pairs=exact)


def heldout(modality, source):
    body, provenance = public(f"{HF}/{modality}/public", 90_000)
    indices = json.loads(body)
    if provenance["pagination"] or any(entry["type"] != "file" for entry in indices):
        raise ValueError("Incomplete held-out product tree")
    files = [PurePosixPath(entry["path"]).name for entry in indices]
    native_ids = {name.removesuffix(".SAFE.zip") for name in files}
    if len(native_ids) != 150:
        raise ValueError("Held-out scene cardinality differs from the independently verified release")
    return dict(receipt=provenance, id_set_digest=sha256("\n".join(sorted(native_ids)).encode()).hexdigest(),
                files=len(files), public_label_files=sum(name.endswith(".csv") for name in files),
                **compare_products(native_ids, source)), native_ids


def official_table(source, trees):
    raw, evidence = public(AUTHOR_MAP, 1_100_000)
    rows = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    by_split = Counter(row["DATA_PARTITION"] for row in rows)
    focused = {kind: {row[f"{kind}_product_identifier"].removesuffix(".SAFE") for row in rows if row["DATA_PARTITION"] == "public"}
               for kind in ("GRD", "SLC")}
    equality = {kind: trees[kind] == value for kind, value in focused.items()}
    if not all(equality.values()):
        raise ValueError("Public data trees and author correspondence inventory disagree")
    return dict(receipt=evidence, partition_counts=dict(by_split), public_source_id_sets_equal=equality,
                public_checks={kind: compare_products(names, source) for kind, names in focused.items()})


def decode_coordinates(payload):
    header, _, encoded = payload.partition(b"\nData:\n")
    columns = {}
    position = 0
    for label, size in re.findall(rb"Float32 (\w+)\[obs = (\d+)\];", header):
        count = int(size)
        n0, n1 = struct.unpack_from(">II", encoded, position)
        if not n0 == n1 == count:
            raise ValueError("Official DAP array element counts disagree")
        columns[label.decode()] = np.frombuffer(encoded, dtype=">f4", count=count, offset=position + 8)
        position += 8 + 4*count
    if set(columns) != {"lat", "lon"} or position != len(encoded) or len(columns["lat"]) != len(columns["lon"]):
        raise ValueError("The DAP file did not provide complete aligned latitude and longitude arrays")
    return columns


def icoads(product, geometry):
    raw, provenance = public(DAILY + ".dods?lat,lon", 1_500_000)
    coords = decode_coordinates(raw)
    lon = (coords["lon"].astype(float) + 180) % 360 - 180
    lat = coords["lat"].astype(float)
    valid = np.isfinite(lon) & np.isfinite(lat)
    xx1, yy1, xx2, yy2 = geometry.bounds
    box = valid & (lon >= xx1) & (lon <= xx2) & (lat >= yy1) & (lat <= yy2)
    exact = int(shapely.covers(geometry, shapely.points(lon[box], lat[box])).sum())
    regional = int((valid & (lon >= -92) & (lon <= -80) & (lat >= 11) & (lat <= 23)).sum())
    if regional == 0:
        raise ValueError("Expected observation support in the wider positive-control region")
    return dict(receipt=provenance, raw_product=product, complete_day_records=int(len(lon)), finite_records=int(valid.sum()),
                wider_box_coverage_records=regional, wider_box_wgs84=[-92, 11, -80, 23],
                raw_nominal_bbox_records=int(box.sum()), raw_nominal_polygon_records=exact,
                observed_variables=list(coords.keys()), identities_read=0)


def osmc(product, shape_, half_s):
    _, begin, stop = parse(product)
    xmin, ymin, xmax, ymax = shape_.bounds
    start = (utc(begin) - timedelta(seconds=half_s)).isoformat().replace("+00:00", "Z")
    end = (utc(stop) + timedelta(seconds=half_s)).isoformat().replace("+00:00", "Z")
    constraint = (f"time,latitude,longitude,platform_type&time>={start}&time<={end}"
                  f"&latitude>={ymin}&latitude<={ymax}&longitude>={xmin}&longitude<={xmax}")
    raw, evidence = public(OSMC + "?" + quote(constraint, safe=",&=:-"), 12_000, allow_not_found=True)
    if evidence["status"] == 404 and b"nRows = 0" in raw:
        return dict(receipt=evidence, raw_product=product, window_extension_s=half_s, bbox_records=0, inside_types={})
    if evidence["status"] != 200:
        raise ValueError("Unexpected published weather observation response")
    from shapely.geometry import Point
    rows = list(csv.reader(StringIO(raw.decode("utf-8-sig"))))[2:]
    keep = [kind for _,lat,lon,kind in rows if shape_.covers(Point(float(lon), float(lat)))]
    return dict(receipt=evidence, raw_product=product, window_extension_s=half_s,
                bbox_records=len(rows), inside_types=dict(Counter(keep)))


def run(cache):
    source = registry(cache)
    honduras, = [name for name in source if HONDURAS in name]
    ireland, = [name for name in source if IRELAND in name]
    with ThreadPoolExecutor(7) as workers:
        sarfish = {k: workers.submit(heldout, k, source) for k in ("GRD","SLC")}
        daily = workers.submit(icoads, honduras, source[honduras])
        observations = [workers.submit(osmc, case, source[case], span) for case,span in ((honduras,180),(honduras,1800),(ireland,1800))]
        results, trees = {}, {}
        for kind, future in sarfish.items():
            results[kind], trees[kind] = future.result()
        crosscheck = workers.submit(official_table, source, trees)
        return dict(raw_catalogue_products=len(source), undisclosed_test_labels_read=0, new_vessel_references=0,
                    raw_signal_bytes_read=0, sarfish_public_file_index=results, sarfish_correspondence=crosscheck.result(),
                    icoads_honduras=daily.result(), osmc=[future.result() for future in observations])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("catalog_cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = run(args.catalog_cache)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
