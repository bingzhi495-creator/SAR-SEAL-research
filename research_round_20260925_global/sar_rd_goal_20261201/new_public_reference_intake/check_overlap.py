"""Compare three public marine references with the existing public RFInject catalogue."""
import argparse
import csv
from datetime import date, datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import stat
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from shapely.geometry import Polygon, shape
from shapely.ops import unary_union


EMBED = "https://huggingface.co/datasets/embed2scale/S1-single-ship-downstream/resolve/main/ship_labels_metadata.csv"
WAKE = "https://zenodo.org/api/records/14197227/files/s1_metadata.ods/content"
CHANNEL = "https://zenodo.org/api/records/17491518/files/AOI.geojson/content"
MINUTE_WINDOW_SECONDS = 180


def ordinary(path):
    for current in (path, *path.parents):
        attributes = getattr(current.stat(), "st_file_attributes", 0)
        if (current.name.lower() == "private" or current.is_symlink()
                or attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise ValueError(f"Expected ordinary public catalogue output: {current}")
    return path


def read_public_metadata(url, expected):
    for attempt in range(2):
        try:
            with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=12) as response:
                assert response.status == 200
                body = response.read(expected + 1)
            break
        except TimeoutError:
            if attempt:
                raise
    assert len(body) == expected, url
    return body, {"url": url, "bytes_read": len(body), "sha256": sha256(body).hexdigest()}


def timestamp(value):
    return datetime.strptime(value.upper(), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def close_matches(first, second, gate):
    return sum(any(abs((a - b).total_seconds()) <= gate for b in second) for a in first)


def read_inventory(folder):
    files = sorted(folder.glob("cmr[0-9]*.json"))
    entries = {key: value for path in files
               for key, value in json.loads(ordinary(path).read_bytes()).items()}
    paths = json.loads(ordinary(folder / "names.json").read_bytes())
    assert len(paths) == len(set(paths)) == 145 and len(entries) == 144
    times = [timestamp(name.split("-")[5]) for name in paths]
    return times, entries


def embed2scale(times):
    body, receipt = read_public_metadata(EMBED, 786958)
    rows = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
    values = [float(row["timestamp_s1"]) for row in rows]
    assert len(values) == 2010
    labels = [datetime.fromtimestamp(value, timezone.utc) for value in values]
    sample_time_scope = {stamp.date() for stamp in labels}
    return {
        **receipt, "metadata_labels": len(labels), "distinct_dates": len(sample_time_scope),
        "earliest_label_time_utc": min(labels).isoformat(), "latest_label_time_utc": max(labels).isoformat(),
        "exact_raw_start_matches": close_matches(times, labels, 0),
        "raw_start_matches_within_180_s_before_spatial_filter": close_matches(times, labels, MINUTE_WINDOW_SECONDS),
        "label_scope": "Independently AIS-associated, manually checked positive single-ship GRD chips",
        "explicit_nonship_labels": False, "full_scene_census": False,
    }


def dlr_wakes(times):
    body, receipt = read_public_metadata(WAKE, 518824)
    with ZipFile(io.BytesIO(body)) as archive:
        assert archive.getinfo("content.xml").file_size <= 32_000_000
        with archive.open("content.xml") as xml:
            rows = []
            for _, row in ET.iterparse(xml, events=("end",)):
                if row.tag.endswith("}table-row") and len(row):
                    rows.append("".join(row[0].itertext()).strip())
                    row.clear()
    assert rows[0] == "ProductID"
    products = set(rows[1:])
    products.discard("")
    safe_products = [p for p in products if p.startswith(("S1A_", "S1B_"))]
    native = {timestamp(p.split("_")[4]) for p in safe_products}
    dates = {d.date() for d in native}
    return {
        **receipt, "metadata_rows": len(rows) - 1, "distinct_product_ids": len(products),
        "native_sentinel_product_ids": len(safe_products), "distinct_native_start_times": len(native),
        "first_unambiguous_native_date": min(dates).isoformat(),
        "last_unambiguous_native_date": max(dates).isoformat(),
        "same_raw_acquisition_date_matches": sum(d.date() in dates for d in times),
        "exact_raw_start_matches": close_matches(times, native, 0),
        "raw_start_matches_within_180_s_before_spatial_filter": close_matches(times, native, MINUTE_WINDOW_SECONDS),
        "label_scope": "AIS-linked ship-wake reference metadata and manually traced wake chips",
        "explicit_nonship_labels": False, "full_scene_census": False,
    }


def english_channel(times, entries):
    body, receipt = read_public_metadata(CHANNEL, 2539)
    aoi = unary_union([shape(row["geometry"]) for row in json.loads(body)["features"]])
    begin, end = date(2023, 7, 1), date(2023, 9, 30)
    eligible = [metadata for identifier, metadata in entries.items()
                if begin <= timestamp(identifier.split("_")[5]).date() <= end]
    assert len(eligible) == sum(begin <= value.date() <= end for value in times)
    intersection = sum(
        aoi.intersection(unary_union([Polygon(ring) for ring in metadata["points"]])).area > 0
        for metadata in eligible
    )
    return {
        **receipt, "start_date_utc": begin.isoformat(), "end_date_utc": end.isoformat(),
        "raw_inventory_items_in_dates": len(eligible), "raw_area_intersections_in_dates": intersection,
        "label_scope": "Regional vessel broadcasts and separate SAR model outputs, plus contextual fixed infrastructure",
        "assessed_ship_and_explicit_nonship_full_scene_census": False,
    }


def check(folder):
    times, entries = read_inventory(folder)
    return {
        "rf_inject_catalogue_size": len(times), "rf_inject_cmr_geojson_products": len(entries),
        "embedded_labels": embed2scale(times), "dlr_wake_labels": dlr_wakes(times),
        "mmdec_channel_coverage": english_channel(times, entries),
        "radar_science_bytes_read": 0, "scores_calculated": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    options = parser.parse_args()
    print(json.dumps(check(options.catalogue_cache.absolute()), indent=2))
