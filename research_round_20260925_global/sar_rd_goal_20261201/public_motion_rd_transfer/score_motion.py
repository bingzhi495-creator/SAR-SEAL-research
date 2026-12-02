"""Score a frozen public CPHD search using one bounded derivative AIS day member."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from io import BytesIO, RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from pyproj import Geod, Transformer
import requests
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import shapely

from measure import CHANNELS, HERE, read, save

URL = "https://zenodo.org/api/records/22169952/files/national_port_ais_2025.zip/content"
SIZE = 490136859
LIMIT = 6 << 20
GEOD = Geod(ellps="WGS84")
RADII = (20., 50., 120.)
FULL_APERTURE_HOUSTON = ("2025-12-04T15:54:00.003328Z", "2025-12-04T15:54:14.765499Z")


class ZipRanges(RawIOBase):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.position = self.bytes_received = 0
        self.etag = None

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        origins = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: SIZE}
        position = origins[whence] + offset
        if not 0 <= position <= SIZE:
            raise ValueError("ZIP seek outside source")
        self.position = position
        return position

    def read(self, length=-1):
        start = self.position
        end = SIZE if length < 0 else min(SIZE, start + length)
        count = end - start
        if count == 0:
            return b""
        if self.bytes_received + count > LIMIT:
            raise ValueError("AIS pilot exceeded anonymous range budget")
        span = f"{start}-{end - 1}"
        headers = {"Range": "bytes=" + span, "Accept-Encoding": "identity"}
        with self.session.get(URL, params={"range_key": span}, headers=headers, stream=True,
                              allow_redirects=False, timeout=(12, 40)) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {span}/{SIZE}":
                raise ValueError("AIS archive did not return the requested interval")
            etag = response.headers.get("ETag")
            if self.etag and etag and etag != self.etag:
                raise ValueError("AIS archive version changed")
            data = response.raw.read(count + 1)
            if len(data) != count:
                raise ValueError("Short AIS archive interval")
        self.bytes_received += count
        self.position = end
        self.etag = etag or self.etag
        return data


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def daily_rows(day, mid, bounds):
    if not re.fullmatch(r"2025-\d{2}-\d{2}", day):
        raise ValueError("The frozen AIS source contains 2025 only")
    member = f"year=2025/month={day[5:7]}/pings_{day}.parquet"
    columns = ["mmsi", "timestamp", "lon", "lat", "vessel_type", "source_file"]
    with requests.Session() as session:
        session.auth = lambda request: request
        ranges = ZipRanges(session)
        with ZipFile(ranges) as archive:
            entry = archive.getinfo(member)
            raw = archive.read(entry)
    frame = parquet.read_table(BytesIO(raw), columns=columns).to_pandas()
    assert set(frame.source_file) == {f"ais-{day}.csv.zst"} and frame.vessel_type.between(70, 89).all()
    time = pd.to_datetime(frame.timestamp, utc=True)
    assert (time == time.dt.floor("s")).all()
    seconds = (time - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    left, bottom, right, top = bounds
    near = (seconds.between(mid - 180., mid + 180.) & frame.lon.between(left - .025, right + .025)
            & frame.lat.between(bottom - .025, top + .025))
    data = zip(frame.mmsi[near], seconds[near], frame.lon[near], frame.lat[near], frame.vessel_type[near], strict=True)
    return list(data), dict(source=URL, zip_member=member, zip_crc32=f"{entry.CRC:08x}", compressed_bytes=entry.compress_size,
                            parsed_member_rows=len(frame), locally_filtered_rows=int(near.sum()), archive_bytes_read=ranges.bytes_received,
                            entire_official_noaa_day_read=False, derivative_cargo_and_tanker_only=True)


def references(rows, clocks, support):
    tracks = defaultdict(set)
    for key, time, x, y, category in rows:
        tracks[key].add((time, x, y, int(category) // 10))
    groups = {f"bracket{v}": [] for v in (30, 60, 120)} | {"direct_short": [], "direct_full": []}
    before, mid, after = clocks
    for observations in tracks.values():
        seq = sorted(observations)
        t = np.asarray([x[0] for x in seq])
        if len(set(t)) != len(t) or len({x[3] for x in seq}) != 1:
            continue
        points = np.asarray([x[1:3] for x in seq])
        at = int(t.searchsorted(mid))
        if 0 < at < len(t):
            lo, hi = t[at - 1], t[at]
            v = points[at - 1] + ((mid - lo) / (hi - lo)) * (points[at] - points[at - 1])
            for limit in (30, 60, 120):
                if max(mid - lo, hi - mid) <= limit:
                    groups[f"bracket{limit}"].append(v)
        for field, (lo, hi) in (("direct_short", (before, after)), ("direct_full", support)):
            candidates = np.flatnonzero((t >= lo) & (t <= hi))
            if len(candidates):
                groups[field].append(points[candidates[np.argmin(np.abs(t[candidates] - mid))]])
    return groups


def match(reference_ll, candidates, trans):
    count = len(candidates)
    if count:
        candidate_ll = np.column_stack(trans.transform(*candidates[:, 1:].T))
    else:
        candidate_ll = np.empty((0, 2))
    distances = np.empty((len(reference_ll), count))
    for i, (lon, lat) in enumerate(reference_ll):
        distances[i] = GEOD.inv(np.full(count, lon), np.full(count, lat), *candidate_ll.T)[-1]
    result = {}
    for r in RADII:
        keep = distances <= r
        if keep.size:
            n = int(np.sum(maximum_bipartite_matching(csr_matrix(keep), perm_type="column") >= 0))
            artificial_cost = (min(keep.shape) + 1) * (r + 1)
            i, j = linear_sum_assignment(np.where(keep, distances, artificial_cost))
            assert int(keep[i, j].sum()) == n
        else:
            n = 0
        result[str(int(r))] = dict(matches=n, references=len(reference_ll), emitted=count,
                                  unassociated_identity_unknown=count - n)
    return result


def run(spec, scratch, outdir):
    path = outdir / "lock.json"
    lock = read(path)
    assert spec["case"] == lock["case"] and lock["CPHD"] == spec["CPHD"]
    data = scratch / "locked_alerts.npz"
    assert lock["locked_npz_sha256"] == sha256(data.read_bytes()).hexdigest()
    assert lock["reference_read"] is False and lock["formal_confirmation_scored"] is False
    with np.load(data, allow_pickle=False) as f:
        polygon = shapely.from_wkb(f["domain_wkb"].tobytes())
        arms = {k: f[k] for k in CHANNELS}
    to_ll = Transformer.from_crs(spec["epsg"], 4326, always_xy=True)
    geo = Transformer.from_crs(4326, spec["epsg"], always_xy=True)
    bounds = to_ll.transform_bounds(*polygon.bounds, densify_pts=21)
    clocks = tuple(map(stamp, lock["windows"][1]["transmit_utc"]))
    assert spec["case"] == "Houston ship channel 2025-12-04 Umbra-07"
    full = tuple(map(stamp, FULL_APERTURE_HOUSTON))
    assert full[0] <= clocks[0] < clocks[1] < clocks[2] <= full[1]
    rows, receipt = daily_rows(spec["day"], clocks[1], bounds)
    groups = references(rows, clocks, full)
    result = {}
    for group, points in groups.items():
        ll = np.asarray(points).reshape(-1, 2)
        xy = np.column_stack(geo.transform(*ll.T))
        inside = shapely.intersects_xy(polygon, *xy.T)
        selected = ll[inside]
        by = {}
        for arm, ranks in arms.items():
            by[arm] = {}
            for label, alerts in (("top5", ranks[:5]), ("top20", ranks[:20]), ("z4", ranks[ranks[:, 0] >= 4])):
                by[arm][label] = match(selected, alerts, to_ll)
        result[group] = dict(scored=len(selected), matches=by)
    save(outdir / "results.json", dict(case=spec["case"], input_lock_sha256=sha256(path.read_bytes()).hexdigest(),
                                       references=result, selected_position_read_only_after_lock=True, archive=receipt,
                                       true_false_alarm_rate_available=False, precision_for_all_actual_ships_available=False,
                                       formal_confirmation_scored=False))
    print("Eligible reference counts:", {k: v["scored"] for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("--output-dir", type=Path, default=HERE)
    a = p.parse_args()
    run(read(a.source), a.scratch, a.output_dir)
