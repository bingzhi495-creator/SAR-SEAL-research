"""Join bounded official AIS prefix rows to the frozen Port Fourchon radar search."""
import argparse
import csv
from hashlib import sha256
from io import RawIOBase, TextIOWrapper
from pathlib import Path

import numpy as np
from pyproj import Transformer
import requests
import shapely
import zstandard

from measure import CHANNELS, read, save
from score_motion import match, references, stamp

URL = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2021/ais-2021-11-16.csv.zst"
SIZE = 237716948
CHUNK = 2 << 20
CAP = 88 << 20
FULL_CLOCK = ("2021-11-16T05:37:05.363017Z", "2021-11-16T05:37:33.525915Z")
EXTRA_CIVIL = {30, 31, 32, 52, *range(60, 70)}


class Prefix(RawIOBase):
    """Never read beyond the small leading subset authorized for this pilot."""
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.total = 0
        self.remaining = memoryview(b"")
        self.etag = None

    def readable(self):
        return True

    def readinto(self, dest):
        if not self.remaining:
            if self.total >= CAP:
                return 0
            first, last = self.total, min(CAP, self.total + CHUNK) - 1
            headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
            if self.etag:
                headers["If-Match"] = self.etag
            with self.session.get(URL, headers=headers, stream=True, timeout=(12, 35),
                                  allow_redirects=False) as response:
                response.raise_for_status()
                tag = response.headers.get("ETag")
                if (response.status_code != 206 or (self.etag and tag != self.etag)
                        or response.headers.get("Content-Range") != f"bytes {first}-{last}/{SIZE}"):
                    raise ValueError("Expected the bounded official AIS archive bytes and ETag")
                payload = response.raw.read(last - first + 2)
                if len(payload) != last - first + 1:
                    raise ValueError("Short official AIS interval")
            self.etag = tag
            self.remaining = memoryview(payload)
            self.total += len(payload)
        used = min(len(dest), len(self.remaining))
        dest[:used] = self.remaining[:used]
        self.remaining = self.remaining[used:]
        return used


def observed_rows(bounds, low, high):
    assert CAP < SIZE
    min_lon, min_lat, max_lon, max_lat = bounds
    previous = first_stamp = max_stamp = ""
    regressions = processed = 0
    selected = []
    passed_window = False
    with requests.Session() as session:
        session.auth = lambda request: request
        byte_source = Prefix(session)
        with TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(byte_source),
                           encoding="utf-8-sig", newline="") as text:
            csv_rows = csv.reader(text)
            header = next(csv_rows)
            t, k, x, y, c = [header.index(name) for name in ("base_date_time", "mmsi", "longitude", "latitude", "vessel_type")]
            for row in csv_rows:
                if len(row) != len(header):
                    continue
                date = row[t][:19].replace(" ", "T", 1)
                if not date.startswith("2021-11-16T"):
                    raise ValueError("Unexpected time encoding or calendar day in official prefix")
                processed += 1
                if not first_stamp:
                    first_stamp = date
                regressions += int(date < previous)
                previous, max_stamp = date, max(date, max_stamp)
                if date > high and regressions == 0:
                    passed_window = True
                    break
                if low <= date <= high:
                    try:
                        lon, lat, code = float(row[x]), float(row[y]), int(row[c])
                    except ValueError:
                        continue
                    if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat and row[k]:
                        selected.append((row[k], stamp(date + "Z"), lon, lat, code))
    return selected, dict(url=URL, bytes_received=byte_source.total, archive_bytes=SIZE, maximum_input_bytes=CAP,
                          etag=byte_source.etag, prefix_end_time_utc=max_stamp + "Z",
                          first_time_utc=first_stamp + "Z", parsed_prefix_rows=processed,
                          observed_prefix_time_regressions=regressions, passed_requested_window=passed_window,
                          rows_in_time_bounds=len(selected), entire_official_day_read=False,
                          remaining_archive_time_order_unverified=True)


def run(spec, cache):
    lock_file = cache / "lock.json"
    lock = read(lock_file)
    assert lock["case"] == spec["case"] and not lock["reference_read"] and not lock["formal_confirmation_scored"]
    assert lock["companion_stac_overlap"] and not lock["posthoc_support_diagnostic"]
    source = cache / "locked_alerts.npz"
    assert lock["locked_npz_sha256"] == sha256(source.read_bytes()).hexdigest()
    with np.load(source, allow_pickle=False) as data:
        domain = shapely.from_wkb(data["domain_wkb"].tobytes())
        arms = {channel: data[channel] for channel in CHANNELS}
    to_ll = Transformer.from_crs(spec["epsg"], 4326, always_xy=True)
    to_utm = Transformer.from_crs(4326, spec["epsg"], always_xy=True)
    bounds = to_ll.transform_bounds(*domain.bounds, densify_pts=21)
    pad = .01
    bounds = (bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad)
    short = tuple(map(stamp, lock["windows"][1]["transmit_utc"]))
    full = tuple(map(stamp, FULL_CLOCK))
    rows, intake = observed_rows(bounds, "2021-11-16T05:34:00", "2021-11-16T05:40:30")
    collections = {
        "cargo_tanker": [r for r in rows if 70 <= r[-1] <= 89],
        "additional_civil": [r for r in rows if r[-1] in EXTRA_CIVIL],
    }
    outcome = {}
    for name, collection in collections.items():
        groups = references(collection, short, full)
        outcome[name] = {}
        for group, positions in groups.items():
            ll = np.asarray(positions).reshape(-1, 2)
            e, n = to_utm.transform(*ll.T)
            inside = shapely.intersects_xy(domain, e, n)
            selected = ll[inside]
            grouped = {}
            for arm, ranks in arms.items():
                grouped[arm] = {k: match(selected, arr, to_ll) for k, arr in
                                (("top5", ranks[:5]), ("top20", ranks[:20]), ("z4", ranks[ranks[:, 0] >= 4]))}
            outcome[name][group] = dict(scored=len(selected), matches=grouped)
    save(cache / "results.json", dict(case=spec["case"], input_lock_sha256=sha256(lock_file.read_bytes()).hexdigest(),
                                     archive=intake, cargo_tanker_primary=True, references=outcome,
                                     formal_confirmation_scored=False, precision_and_false_alarm_rate_available=False))
    print("Observed archive prefix bytes:", intake["bytes_received"], "ended at:", intake["prefix_end_time_utc"], flush=True)
    print({name: {k: v["scored"] for k, v in groups.items()} for name, groups in outcome.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("frozen_cache", type=Path)
    args = parser.parse_args()
    run(read(args.source), args.frozen_cache)
