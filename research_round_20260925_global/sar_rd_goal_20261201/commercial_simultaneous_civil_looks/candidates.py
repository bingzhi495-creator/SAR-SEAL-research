"""Screen bounded open-radar catalogue metadata for distinct-platform simultaneous looks."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
import json
from math import cos, radians
from pathlib import Path

import pyarrow.parquet as pq
import requests
import shapely
from shapely.geometry import Point


BASE = "https://raw.githubusercontent.com/Jack-Hayes/commerical-sar-stac/main/parquets/"
LINKS = {"umbra": BASE + "umbra/umbra.parquet", "capella": BASE + "capella/capella_CPHD.parquet",
         "iceye": BASE + "iceye/iceye.parquet"}
UMBRA_BYTES = 9_246_001
UMBRA_ETAG = '"7c99fb2f4237e1d704d3988a129d995cdaf628892098ec3bcc65c8594941c8d4"'
UMBRA_COLUMNS = {"geometry", "id", "links", "platform", "sat:orbit_state", "start_datetime", "end_datetime",
                 "view:azimuth", "view:incidence_angle", "sar:observation_direction", "umbra:task_id"}
MIN_AREA_KM2 = 1.
MAX_GAP_S = 150.
PUBLIC_COMMERCIAL_PORTS = {
    "Rotterdam": (4.07, 51.96), "Antwerp": (4.35, 51.29), "Hamburg": (9.94, 53.53),
    "Valencia": (-.31,39.43), "Barcelona": (2.17,41.31), "Genoa": (8.90,44.39),
    "Singapore": (103.74,1.27), "Ningbo-Zhoushan": (122.06,29.92), "Shanghai": (121.96,30.63),
    "Busan": (128.82,35.07), "Sydney": (151.22,-33.85), "Melbourne": (144.84,-37.88),
    "Durban": (31.05,-29.88), "Cape Town": (18.42,-33.90), "Marseille": (5.31,43.35),
    "Boston": (-71.02,42.35), "New York-Newark": (-74.09,40.66), "Baltimore": (-76.55,39.25),
    "Charleston": (-79.92,32.83), "Savannah": (-81.12,32.12), "Houston": (-95.0,29.69),
    "Long Beach": (-118.22,33.73), "San Francisco": (-122.39,37.80), "Seattle": (-122.35,47.59),
}


def request(url, cap, interval=None, etag=None):
    headers = {"Accept-Encoding": "identity"}
    if interval:
        lower, stop = interval
        headers["Range"] = f"bytes={lower}-{stop-1}"
    with requests.get(url, headers=headers, timeout=(7, 20), stream=True,
                      allow_redirects=False, auth=lambda z:z) as response:
        response.raise_for_status()
        if interval and (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {lower}-{stop-1}/{UMBRA_BYTES}"
                         or response.headers.get("ETag") != etag):
            raise ValueError("Umbra discovery index changed or the range is not exact")
        body = response.raw.read(cap + 1, decode_content=True)
    if len(body) > cap or (interval and len(body) != stop - lower):
        raise ValueError("Catalogue response did not satisfy its scoped size")
    return body


def umbra_index():
    # Parquet is public catalogue metadata. Only footer and required column chunks are read.
    size = UMBRA_BYTES
    start = size - 65536
    tail = request(LINKS["umbra"], size-start, (start,size), UMBRA_ETAG)
    index = bytearray(size)
    index[:4] = b"PAR1"
    index[start:] = tail
    meta = pq.ParquetFile(BytesIO(index)).metadata
    ranges = []
    for group in range(meta.num_row_groups):
        row = meta.row_group(group)
        for i in range(meta.num_columns):
            column = row.column(i)
            if column.path_in_schema.split(".")[0] not in UMBRA_COLUMNS:
                continue
            begin = min(column.data_page_offset, column.dictionary_page_offset or column.data_page_offset)
            ranges.append((begin, begin + column.total_compressed_size))
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo - merged[-1][1] < 256:
            merged[-1] = (merged[-1][0], max(merged[-1][1],hi))
        else:
            merged.append((lo,hi))
    accepted = sum(hi-lo for lo,hi in merged)
    if accepted > 3_400_000:
        raise ValueError("Unexpectedly wide metadata projection")
    with ThreadPoolExecutor(6) as pool:
        pulls = [pool.submit(request, LINKS["umbra"], hi-lo, (lo,hi), UMBRA_ETAG) for lo,hi in merged]
        parts = [result.result() for result in pulls]
    for (lo,hi), part in zip(merged, parts):
        index[lo:hi] = part
    rows = pq.read_table(BytesIO(index), columns=sorted(UMBRA_COLUMNS)).to_pylist()
    return rows, dict(source=LINKS["umbra"], indexed_rows=len(rows), published_bytes=size, etag=UMBRA_ETAG,
                      metadata_bytes=accepted+len(tail), selected_columns=sorted(UMBRA_COLUMNS),
                      ranges=[[lo,hi,sha256(part).hexdigest()] for (lo,hi),part in zip(merged,parts)])


def fetch_index(provider):
    if provider == "umbra":
        rows, meta = umbra_index()
    else:
        raw = request(LINKS[provider], 750_000)
        rows = pq.read_table(BytesIO(raw)).to_pylist()
        meta = dict(source=LINKS[provider], indexed_rows=len(rows), metadata_bytes=len(raw), sha256=sha256(raw).hexdigest())
    for row in rows:
        row["provider"] = provider
        row["geometry"] = shapely.make_valid(shapely.from_wkb(row["geometry"]))
    return rows, meta


def port_for(point):
    distances = [(name, (point.x-x)**2 * cos(radians(point.y))**2 + (point.y-y)**2)
                 for name,(x,y) in PUBLIC_COMMERCIAL_PORTS.items()]
    port, squared = min(distances, key=lambda x:x[1])
    return (port, 111.*squared**.5) if squared <= .75**2 else (None, None)


def export_scene(row):
    link = next((item["href"] for item in row["links"] if item["rel"] == "self"), None)
    return dict(provider=row["provider"], platform=row["platform"], product_id=row["id"], public_stac=link,
                start=row["start_datetime"].isoformat(), end=row["end_datetime"].isoformat(),
                stac_azimuth_deg=row.get("view:azimuth"), stac_incidence_deg=row.get("view:incidence_angle"),
                look_direction=row.get("sar:observation_direction"), orbit_state=row.get("sat:orbit_state"),
                task_id=row.get("umbra:task_id"))


def pairs():
    with ThreadPoolExecutor(3) as workers:
        received = dict(zip(LINKS, workers.map(fetch_index, LINKS)))
    all_rows = [r for rows,_ in received.values() for r in rows]
    records = sorted((r for r in all_rows if r["start_datetime"] is not None and r["end_datetime"] is not None and r["platform"]),
                     key=lambda r:r["start_datetime"])
    counts = Counter()
    scope = []
    for i,a in enumerate(records):
        for j in range(i+1,len(records)):
            b = records[j]
            if (b["start_datetime"]-a["end_datetime"]).total_seconds() > MAX_GAP_S:
                break
            if a["platform"].casefold() == b["platform"].casefold():
                continue
            common = a["geometry"].intersection(b["geometry"])
            if common.is_empty:
                continue
            centroid = common.centroid
            area = common.area*12364.*cos(radians(centroid.y))
            if area < MIN_AREA_KM2:
                continue
            interval_gap_s = (max(a["start_datetime"], b["start_datetime"]) - min(a["end_datetime"], b["end_datetime"])).total_seconds()
            counts["all_independent_nominal_spatial_temporal_pairs"] += 1
            counts["true_nominal_time_overlap"] += int(interval_gap_s < 0)
            port, dist = port_for(centroid)
            if port is None:
                continue
            azs = [r.get("view:azimuth") for r in (a,b)]
            azdiff = abs((azs[0]-azs[1]+180)%360-180) if not any(x is None for x in azs) else None
            counts["public_commercial_port_time_overlap"] += int(interval_gap_s < 0)
            scope.append(dict(official_sources=[export_scene(r) for r in (a,b)], commercial_port_context=port,
                              nearest_port_km=round(dist,3), approximate_nominal_common_area_km2=round(area,3),
                              gap_seconds_signed=interval_gap_s,
                              oriented_stac_azimuth_difference_deg=round(azdiff,4) if azdiff is not None else None))
    def order(item):
        delta = item["oriented_stac_azimuth_difference_deg"] or 0.
        return item["gap_seconds_signed"] >= 0, -min(delta, 180.-delta), item["gap_seconds_signed"]

    scope.sort(key=order)
    return dict(catalogues={name:info for name,(_,info) in received.items()}, counts=dict(counts),
                port_candidates=scope, min_common_area_km2=MIN_AREA_KM2, max_nominal_gap_s=MAX_GAP_S,
                excluded_missing_timing=len(all_rows)-len(records), radar_measurement_bytes=0)


if __name__ == "__main__":
    from argparse import ArgumentParser
    args = ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    report = pairs()
    args.parse_args().output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"]), flush=True)
    for item in report["port_candidates"][:16]:
        print(item["commercial_port_context"], item["gap_seconds_signed"], item["oriented_stac_azimuth_difference_deg"],
              item["approximate_nominal_common_area_km2"], [x["product_id"] for x in item["official_sources"]], flush=True)
