"""Join complete public Embed2Scale crop metadata to the verified RAW catalogue."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from collections import Counter
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import re
import runpy

import numpy as np
import shapely


HERE = Path(__file__).resolve().parent
REVISION = "f72be474b44c339ef9870f4a2641c99589d7c6b9"
BASE = f"https://huggingface.co/datasets/embed2scale/S1-single-ship-downstream/resolve/{REVISION}"
FILES = {
    "ship_labels_metadata.csv": 800_000,
    "labels/vessel_x__regr.csv": 90_000,
    "labels/vessel_y__regr.csv": 90_000,
}


def run(cache):
    source = runpy.run_path(str(HERE.parent / "sarfish_holdout_honduras_reference" / "probe.py"))
    registry = source["registry"](cache)
    with ThreadPoolExecutor(3) as workers:
        futures = {file: workers.submit(source["public"], f"{BASE}/{file}", cap)
                   for file, cap in FILES.items()}
        files = {file: job.result() for file, job in futures.items()}
    tables = {file: list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))
              for file, (data, _) in files.items()}
    metadata = tables["ship_labels_metadata.csv"]
    if any(len(table) != 2_010 for table in tables.values()):
        raise ValueError("Published metadata and label split cardinalities changed")
    file_ids = {row["file_name"] for row in metadata}
    if len(file_ids) != 2_010:
        raise ValueError("Duplicate image identifiers")
    for axis in ("x", "y"):
        labels = tables[f"labels/vessel_{axis}__regr.csv"]
        if {item["id"] for item in labels} != file_ids:
            raise ValueError("Regression labels and metadata do not reference the same crop IDs")
        expected = {row["file_name"]: float(row[f"vessel_{axis}"]) for row in metadata}
        if not all(np.isclose(float(item["label"]), expected[item["id"]],
                              atol=1e-5, rtol=0.0) for item in labels):
            raise ValueError("Regression labels do not match source pixel coordinates")

    seconds = np.array([int(row["timestamp_s1"]) for row in metadata], dtype=np.int64)
    seconds_utc = tuple(datetime.fromtimestamp(int(second), timezone.utc) for second in seconds)
    observation_days = {item.date() for item in seconds_utc}
    file_days = [datetime.strptime(row["time_id"], "time%Y%m%d").date() for row in metadata]
    date_differences = Counter((instant.date() - file_day).days
                               for instant, file_day in zip(seconds_utc, file_days))
    positions = shapely.points([(float(row["vessel_longitude"]), float(row["vessel_latitude"]))
                               for row in metadata])
    bounds = shapely.from_wkt([row["geometry"] for row in metadata])
    if not np.all(shapely.is_valid(bounds)) or np.any(shapely.is_empty(bounds)):
        raise ValueError("Source contains missing or invalid vessel geometry")
    if not np.all(shapely.is_valid(positions)):
        raise ValueError("Source contains invalid vessel position")
    regex = re.compile(r"\bS1[A-D]_IW_(?:SLC|GRDH|GRDM|RAW)", flags=re.I)
    clock_grid = np.array([0, 1, 30, 60, 180, 1_200])
    clock_count = np.zeros(len(clock_grid), dtype=int)
    joint_count = np.zeros_like(clock_count)
    same_day_products = spatial_pairs = center_pairs = both_pairs = 0
    alternate_date_products = 0
    alternate_day_joint_pairs = 0
    min_delay = np.inf
    for name, footprint in registry.items():
        _, start, stop = source["parse"](name)
        start, stop = source["utc"](start), source["utc"](stop)
        same_day_products += start.date() in observation_days
        alternate_day = np.array([start.date() == day for day in file_days])
        alternate_date_products += bool(alternate_day.any())
        delta = np.maximum.reduce((int(start.timestamp()) - seconds,
                                  seconds - int(stop.timestamp()), np.zeros_like(seconds)))
        time_pairs = delta[:, None] <= clock_grid
        center = shapely.covers(footprint, positions)
        polygon = shapely.intersects(footprint, bounds)
        spatial_pairs += int(polygon.sum())
        center_pairs += int(center.sum())
        both_pairs += int((polygon | center).sum())
        alternate_day_joint_pairs += int((alternate_day & (polygon | center)).sum())
        clock_count += time_pairs.sum(axis=0)
        joint_count += (time_pairs & (polygon | center)[:, None]).sum(axis=0)
        min_delay = min(min_delay, float(delta.min()))
    return {
        "provider_revision": REVISION,
        "files": {file: {"row_count": len(tables[file]), **proof}
                  for file, (_, proof) in files.items()},
        "distinct_s1_acquisition_seconds": len(set(seconds)),
        "distinct_utc_days": len(observation_days),
        "utc_day_minus_file_time_id_day_histogram": dict(date_differences),
        "first_s1_utc": min(seconds_utc).isoformat(),
        "last_s1_utc": max(seconds_utc).isoformat(),
        "explicit_product_identifiers_in_file_names": sum(bool(regex.search(name)) for name in file_ids),
        "independent_registry_products": len(registry),
        "tested_pairs": len(registry) * len(metadata),
        "products_sharing_a_utc_day": same_day_products,
        "products_sharing_a_file_time_id_day": alternate_date_products,
        "file_time_id_day_pairs_meeting_either_geometric_test": alternate_day_joint_pairs,
        "nominal_polygon_pairs_intersecting_published_vessel_box": spatial_pairs,
        "nominal_polygon_pairs_covering_published_vessel_centre": center_pairs,
        "pairs_meeting_either_geometric_test": both_pairs,
        "smallest_any_pair_unsigned_interval_gap_s": min_delay,
        "time_only_pairs_by_extension_s": {str(k): int(n) for k, n in zip(clock_grid, clock_count)},
        "joint_pairs_by_extension_s": {str(k): int(n) for k, n in zip(clock_grid, joint_count)},
        "new_whole_sea_scoring_area_km2": 0,
        "new_scoring_vessels": 0,
        "radar_or_focused_image_bytes_read": 0,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_raw_catalogue", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.ordinary_raw_catalogue), indent=2, sort_keys=True, allow_nan=False))
