"""Match independently published civilian AIS in native-clock common footprints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

from author_paired import ARCHIVE, RECORD, read_day
from native_clock import PRODUCTS, native_pair
from probe import aggregate, domain
import scan_coverage


def registered_counts(receipt, geo, frame):
    tx = [pd.Timestamp(utc) for utc in receipt["tx"]["orbit_aligned_first_middle_last_utc"]]
    scope = (geo, *tx)
    start, end, west, south, east, north = domain(scope)
    times = pd.to_datetime(frame.timestamp, utc=True)
    retained = times.between(start, end) & frame.lon.between(west, east) & frame.lat.between(south, north)
    rows = frame.loc[retained]
    results = aggregate(zip(rows.mmsi, times[retained], rows.lon, rows.lat, rows.vessel_type), scope)
    results["direct_aligned_interval"] = results.pop("direct_nominal_interval")
    return {"native_receipt": receipt, "ais_expanded_rows": len(rows), "independent_civilian_counts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    session = requests.Session()
    session.trust_env = False
    expected_zip_size = 521_436_964
    ranges = scan_coverage.RangedZip(session, ARCHIVE, expected_zip_size)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pairs = pool.map(lambda stem: native_pair(stem, return_geometry=True), PRODUCTS)
        result = {"reference_record": RECORD, "reference_archive": ARCHIVE,
                  "target_types": "author subset historically derived from NOAA, cargo ships and tankers",
                  "rows": [], "radar_detector_ran": False}
        with ZipFile(ranges) as archive:
            for receipt, geo in pairs:
                day = receipt["tx"]["orbit_aligned_first_middle_last_utc"][1][:10]
                frame, member = read_day(archive, day)
                row = registered_counts(receipt, geo, frame)
                row["AIS_archive_member"] = member
                print(day, row["ais_expanded_rows"], row["independent_civilian_counts"], flush=True)
                result["rows"].append(row)
    result["AIS_read_bytes"] = ranges.body_bytes
    result["AIS_range_requests"] = ranges.requests
    options.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
