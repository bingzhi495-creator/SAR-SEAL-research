"""Compute whole-product civil broadcast counts in memory. Publish no entity records."""
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from zipfile import ZipFile

import pandas as pd
from shapely.geometry import Point
from shapely.prepared import prep

from fetch_public import AIS, CACHE, DAY, HERE, ZARR
from inventory import catalog, store, water_masks

TYPES = {"Cargo", "Passenger", "Tanker", "Fishing", "Tug"}


def main():
    source = CACHE / f"aisdk-{DAY}.zip"
    row, = [r for r in catalog() if r[0] == ZARR]
    dk, ocean = water_masks()
    sea = row[2].intersection(ocean)
    domains = {"whole_product_sea": prep(sea),
               "whole_product_sea_inside_danish_domain": prep(sea.intersection(dk))}
    start, end = [datetime.strptime(s, "%Y%m%dT%H%M%S") for s in ZARR.upper().split("-")[5:7]]
    mid = start + (end - start) / 2
    low, high = [(mid + timedelta(seconds=i)).strftime("%d/%m/%Y %H:%M:%S") for i in (-60, 60)]
    cols = ["# Timestamp", "Type of mobile", "MMSI", "Ship type", "Longitude", "Latitude"]
    tracks = defaultdict(list)
    row_count = 0
    with ZipFile(source) as z:
        filename, = [s for s in z.namelist() if s.lower().endswith(".csv")]
        with z.open(filename) as f:
            for block in pd.read_csv(f, usecols=cols, dtype=str, chunksize=160000,
                                     encoding="utf-8-sig", encoding_errors="replace", keep_default_na=False):
                row_count += len(block)
                subset = block.loc[block["# Timestamp"].between(low, high) &
                                   block["Type of mobile"].isin({"Class A", "Class B"}) &
                                   block["Ship type"].isin(TYPES),cols]
                for time, _, ident, kind, lon, lat in subset.itertuples(index=False, name=None):
                    if not ident:
                        continue
                    try:
                        x, y = float(lon), float(lat)
                    except ValueError:
                        continue
                    if -180 <= x <= 180 and -90 <= y <= 90:
                        dt = (datetime.strptime(time, "%d/%m/%Y %H:%M:%S") - mid).total_seconds()
                        tracks[ident].append((dt, x, y, kind))
        checksum = z.getinfo(filename).CRC
    counts = {name: {v: Counter() for v in (15, 30, 60)} for name in domains}
    within = Counter()
    for records in tracks.values():
        records = sorted(set(records))
        for name, poly in domains.items():
            if any(start <= mid + timedelta(seconds=s) <= end and poly.covers(Point(x, y))
                   for s, x, y, kind in records):
                within[name] += 1
        times = [r[0] for r in records]
        j = bisect_left(times, 0)
        if j < len(records) and records[j][0] == 0:
            a = b = records[j]
            location = Point(a[1], a[2])
        elif 0 < j < len(records):
            a, b = records[j-1], records[j]
            w = -a[0] / (b[0] - a[0])
            location = Point(a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]))
        else:
            continue
        for name, poly in domains.items():
            if poly.covers(location):
                for window in counts[name]:
                    if max(-a[0], b[0]) <= window:
                        counts[name][window][a[3]] += 1
    results = {name: {"reported_during_product": within[name],
                     "bracket_counts": {k: sum(v.values()) for k,v in table.items()},
                     "categories_at_30s": {k: table[30][k] for k in sorted(TYPES)}}
               for name, table in counts.items()}
    assert all(results["whole_product_sea"]["bracket_counts"][w] >=
               results["whole_product_sea_inside_danish_domain"]["bracket_counts"][w] for w in (15,30,60))
    store(HERE / "civilian_counts.json", dict(source=AIS, archive_bytes=source.stat().st_size,
          archive_member_crc32=f"{checksum:08x}", rows_read_through_crc=row_count,
          product_mid_utc=mid.isoformat(), product_start_utc=start.isoformat(), product_stop_utc=end.isoformat(),
          mobile_classes=["Class A", "Class B"], scopes=results,
          unit="distinct reporting civilian vessel at whole-product time; identities discarded",
          complete_truth=False, burst_association_performed=False, model_output_opened=False))


if __name__ == "__main__":
    main()
