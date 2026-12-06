"""Read the official Arctic and NWS FerryBox archives at Norway's fixed clock."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Geod, Transformer
from shapely import intersects_xy
from shapely.geometry import Point
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "atlantic_baltic_ferrybox_raw_cohort"))
import check_multi_scene as mixed
from read_cmems_ferrybox import VARIABLES, epoch, load_file, sender_geometry

mixed.REGIONS["ARC"] = "INSITU_ARC_PHYBGCWAV_DISCRETE_MYNRT_013_031"
PROFILE = PUBLIC / "norway_06685c_focused_clock_water" / "audit.json"
LOCK = PUBLIC / "norway_06685c_blind_OS_CFAR" / "prelock.json"
DAY = datetime(2024, 3, 11, tzinfo=timezone.utc).timestamp()
WINDOWS = (0, 15, 30, 60, 180)
CAP = 12_000_000
GEOD = Geod(ellps="WGS84")
METRIC = Transformer.from_crs(4326, 3035, always_xy=True)


def clock(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def archive(region):
    base, entries, ledger = mixed.monthly_inventory(region, "202403")
    total = sum(size for _, size in entries)
    assert len(entries) <= 64 and total <= CAP
    with ThreadPoolExecutor(3) as workers:
        records = list(workers.map(lambda entry: load_file(base, entry), entries))
    return region, records, ledger | {"distinct_archive_objects": len(entries), "netcdf_bytes": total}


def rows(entry):
    times, lat, lon, times_qc, positions_qc = [entry[key] for key in VARIABLES]
    times = np.round(times * 86_400 + epoch, 6)
    valid = np.isfinite(times) & np.isfinite(lon) & np.isfinite(lat) & (np.abs(lon) <= 180) & (np.abs(lat) <= 90)
    quality = valid & np.isin(times_qc, (1, 2)) & np.isin(positions_qc, (1, 2))
    same_day = (times >= DAY) & (times < DAY + 86_400)
    return int(valid.sum()), int((valid & same_day).sum()), times[quality & same_day], lon[quality & same_day], lat[quality & same_day]


def interp(t, x, y, query, window):
    if len(t) == 0:
        return None
    left = np.flatnonzero(t <= query)
    right = np.flatnonzero(t >= query)
    if not len(left) or not len(right):
        return None
    a, b = t[left].max(), t[right].min()
    if max(query - a, b - query) > window:
        return None
    pair = [set(zip(x[t==p], y[t==p])) for p in (a, b)]
    if any(len(p) != 1 for p in pair):
        return None
    start, stop = (next(iter(p)) for p in pair)
    if a == b:
        return Point(start)
    bearing, _, meters = GEOD.inv(*start, *stop)
    if meters / (b - a) > 25.:
        return None
    lon, lat, _ = GEOD.fwd(*start, bearing, meters * (query - a) / (b - a))
    return Point(lon, lat)


def summarize(records, source, scope):
    t0, t1 = map(clock, scope["first_last_utc"])
    midpoint = (t0 + t1) / 2
    geom, meta = source
    metric = transform(METRIC.transform, geom)
    direct = {radius: set() for radius in WINDOWS}
    brackets = {radius: 0 for radius in WINDOWS}
    in_day, nearest = set(), []
    eligible_files = 0
    for times, lon, lat in records:
        spatial = intersects_xy(geom, lon, lat)
        in_day.update(zip(times[spatial], lon[spatial], lat[spatial]))
        eligible_files += int(spatial.any())
        delta = np.maximum(np.maximum(t0 - times, times - t1), 0)
        nearby = delta <= 180
        if nearby.any():
            x, y = METRIC.transform(lon[nearby], lat[nearby])
            nearest.append(min(metric.distance(Point(u, v)) for u,v in zip(x,y)))
        for radius in WINDOWS:
            ok = spatial & (delta <= radius)
            direct[radius].update(zip(times[ok], lon[ok], lat[ok]))
            q = interp(times, lon, lat, midpoint, radius)
            brackets[radius] += int(q is not None and geom.covers(q))
    return {"public_burst": meta, "actual_packet_window_utc": scope["first_last_utc"],
            "day_unique_good_qc_positions_inside_catalogue_outline": len(in_day),
            "distinct_content_files_with_a_position_inside_outline_that_day": eligible_files,
            "direct_distinct_positions_within_padding_s": {str(k): len(v) for k,v in direct.items()},
            "files_with_same_file_geodesic_interpolation_inside_outline_per_side_s": brackets,
            "nearest_good_point_within_180_s_to_catalogue_outline_m": round(min(nearest), 2) if nearest else None}


def run():
    fixed = json.loads(PROFILE.read_bytes())["per_group"]
    lock = json.loads(LOCK.read_bytes())
    assert sha256(PROFILE.read_bytes()).hexdigest() == lock["base_area_audit_sha256"]
    groups = {int(g): item["focus"]["concept"] for g,item in fixed.items()}
    with ThreadPoolExecutor(4) as workers:
        data_jobs = [workers.submit(archive, name) for name in ("ARC", "NWS")]
        geo = dict(workers.map(sender_geometry, groups.items()))
        sources = [job.result() for job in data_jobs]
    unique, receipts = {}, {}
    for region, files, ledger in sources:
        receipts[region] = ledger | {"file_source_hashes": [source for _, source in files]}
        for array, receipt in files:
            unique.setdefault(receipt["sha256"], rows(array))
    summaries = {g: summarize([record[2:] for record in unique.values()], source, fixed[str(g)])
                 for g,source in geo.items()}
    return {"source_archives": receipts, "overlapping_content_files_removed": sum(len(x[1]) for x in sources)-len(unique),
            "distinct_content_netcdf_files": len(unique), "all_valid_rows": sum(x[0] for x in unique.values()),
            "same_day_all_valid_rows": sum(x[1] for x in unique.values()),
            "same_day_good_qc_rows": sum(len(x[2]) for x in unique.values()), "groups": summaries,
            "existing_blind_water_area_km2": lock["area_km2"],
            "read_radar_waveform_bytes": 0, "stored_raw_tracks_or_identifier_count": 0,
            "formal_detector_metrics": None}


if __name__ == "__main__":
    result = json.dumps(run(), allow_nan=False, indent=2, sort_keys=True) + "\n"
    (HERE / "cmems_result.json").write_text(result, encoding="utf8", newline="\n")
    print(result, flush=True)
