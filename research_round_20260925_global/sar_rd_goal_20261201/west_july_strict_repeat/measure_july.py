"""Obtain July strict-call prior-peak features before reading individual roles."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724")
CAP = 16 << 20
STATION_RADIUS = 50.
DATE_MARGIN_DAYS = 90
CONTRAST = 8.
DISTANCE = 60.
ARMS = ("repeat", "rotated", "facility_repeat", "facility_rotated")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8")
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def repeat_offsets():
    """Keep the ordered disk and ring samples of historical_image_repeat."""
    y, x = np.mgrid[-8:9, -8:9]
    inner = np.stack([x.ravel(), y.ravel()], axis=1) * 20
    squared = (inner**2).sum(1)
    indexes = np.flatnonzero(squared <= 160**2)
    inner = inner[indexes[np.argsort(squared[indexes], kind="stable")]]
    angle = np.arange(24) * 2 * np.pi / 24
    ring = np.concatenate([np.stack((rad * np.cos(angle), rad * np.sin(angle)), axis=1)
                           for rad in (240, 300, 360)])
    return inner, np.vstack((inner, ring))


def moments(pair, inner):
    """Match the old independently chosen peaks, 90% common disk and per-image ring."""
    n = len(inner)
    common = np.isfinite(pair[:, :, :n]).all(0)
    rings = pair[:, :, n:]
    ok = (common.mean(1) >= .9) & (np.isfinite(rings).mean(2) >= .9).all(0)
    inds = np.argmax(np.where(common[None, :, :], pair[:, :, :n], -np.inf), axis=2)
    scores = np.take_along_axis(pair[:, :, :n], inds[:, :, None], 2)[:, :, 0]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        contrast = scores - np.nanmedian(rings, axis=2)
    pos = inner[inds]
    dist = np.linalg.norm(pos[0] - pos[1], axis=1)
    rotated = np.linalg.norm(pos[0] + pos[1], axis=1)
    result = np.column_stack((contrast.T, dist, rotated))
    result[~ok] = np.nan
    return result


def verify_source(day, lag, assets, source):
    when = datetime.strptime(day, "%Y%m%d").date()
    platform = source["groups"][2][0]["product"].split("_")[0]
    for entry in assets:
        tag, _, flavor = entry["product"].partition("_IW_GRDH_1SDV_")
        stamp, _, orbit, _ = flavor.split("_", 3)
        if tag != platform or int(orbit) != source["absolute_orbit"] - lag // 12 * 175:
            raise ValueError("Unexpected platform or repeat orbit")
        if datetime.strptime(stamp, "%Y%m%dT%H%M%S").date() != when - timedelta(days=lag):
            raise ValueError("Unexpected public prior-pass date")


def read_asset(asset, zone, points, empty_cache):
    from raster import GRD
    try:
        reader = GRD(asset["product"], asset["measurement"], asset["annotation"], zone, empty_cache,
                     fetch=True, max_network_bytes=CAP)
        power = reader.points(points)
    except (FileNotFoundError, OSError, ValueError) as exc:
        return np.full(points.shape[:-1], np.nan), dict(product=asset["product"], error=str(exc))
    assert reader.local_tiles == 0 and reader.network_bytes <= CAP
    return power, dict(
        product=asset["product"], network_bytes=reader.network_bytes, network_tiles=reader.network_tiles,
        network_failures=reader.network_failures, finite_points=int(np.isfinite(power).sum()),
    )


def dated_facilities(data, project, day, zone, origin, centers):
    from catalog import Support
    from catalog_audit import catalogue
    from early_reference import SCENE_FILES
    from pyproj import Transformer

    when = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    product = read(project / SCENE_FILES[day])["product"]
    _, rows = catalogue(product, when.date())
    epoch = when.timestamp() * 1000
    pad = DATE_MARGIN_DAYS * 86400 * 1000
    eligible = [
        (lon, lat) for fields, lon, lat in rows
        if fields["label"] == "oil" and fields["label_confidence"] == "high"
        and fields["structure_start_date"] <= epoch - pad and fields["structure_end_date"] >= epoch + pad
    ]
    if not eligible:
        return np.zeros(len(centers), dtype=bool), {"source_query_completed": True, "eligible_facilities": 0}
    transform = Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    xy = np.column_stack(transform.transform(*np.asarray(eligible).T))
    support = Support(data, day, origin)
    xy = xy[support.contains(support.cells(xy))]
    nearby = cKDTree(xy).query(centers)[0] <= STATION_RADIUS
    return nearby, {"source_query_completed": True, "eligible_facilities": len(xy)}


def prelabel(data, project, cut, empty_cache):
    from source_candidates import candidates

    sources = read(PUBLIC / "west_grd_novelty" / "sources.json")
    inner, offsets = repeat_offsets()
    scanned, records = {}, {}
    for day in DAYS:
        source = sources[day]
        calls, zone, origin = candidates(data, project, day, "full")
        assert zone == source["zone"]
        calls = calls[calls[:, 0] >= cut]
        centers = origin + 20 * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5))
        points = centers[:, None, :] + offsets
        with ThreadPoolExecutor(max_workers=4) as pool:
            groups = []
            for lag, entries in zip((12, 24), source["groups"][:2], strict=True):
                verify_source(day, lag, entries, source)
                groups.append([pool.submit(read_asset, a, zone, points, empty_cache) for a in entries])
            series, receipts = [], []
            for group in groups:
                view = np.full(points.shape[:-1], np.nan)
                for job in group:
                    power, receipt = job.result()
                    np.copyto(view, power, where=~np.isfinite(view))
                    receipts.append(receipt)
                series.append(view)
        values = moments(np.asarray(series), inner)
        support = np.isfinite(values).all(1)
        strong = support & (values[:, :2] >= CONTRAST).all(1)
        repeat = strong & (values[:, 2] <= DISTANCE)
        rotated = strong & (values[:, 3] <= DISTANCE)
        facility_available = True
        try:
            facility, facility_record = dated_facilities(data, project, day, zone, origin, centers)
        except (OSError, ValueError) as exc:
            facility = np.zeros(len(centers), dtype=bool)
            facility_available = False
            facility_record = {"source_query_completed": False, "error": str(exc)}
        flags = dict(repeat=repeat, rotated=rotated, facility_repeat=repeat & facility,
                     facility_rotated=rotated & facility)
        scanned[day] = (calls, support, flags, facility_available)
        records[day] = dict(
            before_old_veto_candidates=len(calls), jointly_measured=int(support.sum()), sources=receipts,
            qualified={key: int(flag.sum()) if facility_available or key in ("repeat", "rotated") else None
                       for key, flag in flags.items()},
            independent_dated_facilities=facility_record,
        )
        print(day, "blind coverage", int(support.sum()), "/", len(calls), flush=True)
    return scanned, records


def role_counts(marks):
    result = Counter(x[1] for x in marks)
    return dict(
        matched_ships=result["tp"], counted_extra=sum(result[x] for x in ("duplicate", "unmatched", "explicit_nonship")),
        role_counts=dict(result),
    )


def replay(data, project, scanned, baseline):
    from study_edge import references, sphere, two_dates
    from score_ground import mark_scene

    rows, totals = {}, {}
    for day, (calls, support, flags, facility_available) in scanned.items():
        truth, grid = references(project, data, day)
        xyz = sphere(calls, grid)
        keep = ~two_dates(project, xyz)
        expected = baseline["days"][day]
        conditions = {"unaltered": np.zeros_like(keep), **flags}
        row = {}
        for key, mask in conditions.items():
            if key.startswith("facility") and not facility_available:
                row[key] = None
                continue
            events = [(float(score), point, 0) for score, point in zip(calls[keep & ~mask, 0], xyz[keep & ~mask], strict=True)]
            marks, merged = mark_scene(truth, events)
            assert merged == 0 and len(marks) == len(events)
            row[key] = role_counts(marks)
        assert row["unaltered"]["role_counts"] == expected
        rows[day] = dict(issued_candidates=int(keep.sum()), jointly_measured_issued=int((keep & support).sum()), arms=row)
    for key in ("unaltered", *ARMS):
        daily = [entry["arms"][key] for entry in rows.values()]
        if any(value is None for value in daily):
            totals[key] = None
        else:
            counts = Counter()
            for value in daily:
                counts.update(value["role_counts"])
            totals[key] = role_counts([(None, name) for name, n in counts.items() for _ in range(n)])
    return rows, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    sys.path[:0] = list(map(str, (args.project / "tools_local", args.project, args.project / "power_rd_projection",
                                  PUBLIC / "west_grd_novelty", PUBLIC / "west_facility_conditional",
                                  PUBLIC / "west_grd_tile_recovery")))
    from history import ordinary

    args.data, args.project = ordinary(args.data.absolute()), ordinary(args.project.absolute())
    base = read(PUBLIC / "west_grd_tile_recovery" / "lock.json")["locked"]["catalogue"]["cal_strict"]["point"]
    with TemporaryDirectory(prefix="july_strict_vh_") as work:
        scanned, blind = prelabel(args.data, args.project, base["threshold"], Path(work))
        assert not any(Path(work).iterdir()), "The sampler must leave no historical data on disk"
    lock = write(HERE / "measurement_before_roles.json", dict(
        dates=blind, score_cut=base["threshold"], cap_per_asset_bytes=CAP,
        contrast_db=CONTRAST, separation_m=DISTANCE, same_support_rotated=True,
        station_radius_m=STATION_RADIUS, facility_date_margin_days=DATE_MARGIN_DAYS,
        individual_reference_roles_read=False, existing_late_diagnostic_rule_reused=True,
    ))
    rows, counts = replay(args.data, args.project, scanned, base)
    write(HERE / "results.json", dict(
        measurement_before_roles_sha256=lock, dates=rows, pooled=counts, reference_ships=88,
        calibration_area_km2=1230.6768, formal_confirmation_scored=False,
        experiment="early-date development transfer of the previously chosen retrospective diagnostic",
    ))


if __name__ == "__main__":
    main()
