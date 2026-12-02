"""Use a full historical AIS day only after six port search outputs are locked."""
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
import sys

import numpy as np
from pyproj import Geod, Transformer
import shapely
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from shapely.ops import transform

from measure import COUNTIES, DATA, EPSG, HERE, PUBLIC, SOURCE, water
from stream_ais import read

sys.path.insert(0, str(PUBLIC / "newark_phase_history"))
import association

RADII = (20, 50, 120)
BRACKETS = (30, 60, 120)
DIRECT = ("direct_short", "direct_whole")
GEOD = Geod(ellps="WGS84")


def save(name, result):
    (HERE / name).write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def geometry():
    blind = json.loads((HERE / "blind.json").read_bytes())
    fixed = blind["positions_sha256"]
    assert blind["frozen_no_labels"] and fixed == sha256((DATA / "water_blind.npz").read_bytes()).hexdigest()
    association.HERE, association.DATA = HERE, DATA
    association.LOCKS = {11: ("", "blind.json", fixed)}
    with np.load(DATA / "plane_cache.npz", allow_pickle=False) as plane:
        axes = plane["xyz"], plane["basis"], float(plane["spacing"])
    _, searched, fields, _, note = association.mesh(11, EPSG, axes)
    source = DATA.parent / "independent_us_port_reference" / "newark" / "common_geometry.geojson"
    common = shapely.from_geojson(source.read_text(encoding="utf-8"))
    expected = json.loads(SOURCE.read_bytes())["area_km2"]["intersection"]
    assert abs(abs(GEOD.geometry_area_perimeter(common)[0]) / 1e6 - expected) < .0001
    water_polygon, _ = water.water_mask(DATA, COUNTIES)
    to_utm = Transformer.from_crs(4326, EPSG, always_xy=True).transform
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True).transform
    common_grid = transform(to_utm, shapely.segmentize(common, .0001))
    wet_grid = transform(Transformer.from_crs(4269, EPSG, always_xy=True).transform,
                         shapely.segmentize(water_polygon.intersection(common.buffer(.01)), .0001))
    wet_common = wet_grid.intersection(common_grid)
    clipped = searched.intersection(wet_common)
    clipped_ll = transform(to_ll, clipped)
    note["searched_and_official_water_and_common_km2"] = sum(
        abs(GEOD.geometry_area_perimeter(orient(part, sign=1))[0])
        for part in shapely.get_parts(clipped_ll) if part.geom_type == "Polygon") / 1e6
    note["alerts_outside_exact_water_and_common"] = {
        name: int((~shapely.intersects_xy(wet_common, *points.T)).sum()) for name, points in fields.items()}
    return common, wet_grid, searched, fields, note


def references(rows, clocks, whole):
    tracks = defaultdict(set)
    for key, t, x, y, code in rows:
        tracks[key].add((t, x, y, association.source.category(code)))
    groups = {f"bracket{n}": [] for n in BRACKETS} | {name: [] for name in DIRECT}
    _, mid, _ = clocks
    stable = 0
    for key, track in tracks.items():
        kinds = {r[3] for r in track}
        if not key or len(kinds) != 1 or "unconfirmed" in kinds:
            continue
        order = sorted(track)
        t = np.asarray([r[0] for r in order])
        if len(np.unique(t)) < len(t):
            continue
        stable += 1
        points = np.asarray([r[1:3] for r in order])
        k = int(np.searchsorted(t, mid))
        if 0 < k < len(t):
            lo, hi = t[k - 1:k + 1]
            interp = ((hi - mid) * points[k - 1] + (mid - lo) * points[k]) / (hi - lo)
            for n in BRACKETS:
                if max(mid - lo, hi - mid) <= n:
                    groups[f"bracket{n}"].append(interp)
        for name, (lo, hi) in zip(DIRECT, ((clocks[0], clocks[2]), whole), strict=True):
            active = np.flatnonzero((t >= lo) & (t <= hi))
            if len(active):
                groups[name].append(points[active[np.argmin(np.abs(t[active] - mid))]])
    return groups, dict(anonymous_local_keys=len(tracks), stable_civil_type_keys=stable)


def score(reader=read, *, archive_name="archive.json", result_name="results.json"):
    common, wet, searched, values, notes = geometry()
    meta = json.loads(SOURCE.read_bytes())
    short = json.loads((HERE / "plane.json").read_bytes())["first_mid_last_transmit_utc"]
    clocks = tuple(datetime.fromisoformat(t).timestamp() for t in short)
    start = datetime.fromisoformat(meta["start_utc"].replace("Z", "+00:00")).timestamp()
    whole = tuple(start + s for s in meta["tx_first_last_s"])
    rows, receipt = reader(clocks[1], common.bounds)
    groups, known = references(rows, clocks, whole)
    save(archive_name, receipt)
    counts, results = {}, {}
    alerts = {name: association.project(points, EPSG, 4326) if len(points) else points
              for name, points in values.items()}
    for name, points in groups.items():
        ll = np.asarray([p for p in points if common.covers(Point(p))]).reshape(-1, 2)
        xy = association.project(ll, 4326, EPSG) if len(ll) else ll
        on_water = shapely.intersects_xy(wet, *xy.T)
        eligible = shapely.intersects_xy(searched, *xy.T) & on_water
        counts[name] = dict(common_nominal=len(ll), mapped_water=int(on_water.sum()), scored=int(eligible.sum()))
        known_count = int(eligible.sum())
        top = {}
        for arm, candidates in alerts.items():
            dist = np.empty((known_count, len(candidates)))
            for i, p in enumerate(ll[eligible]):
                if len(candidates):
                    dist[i] = GEOD.inv(np.full(len(candidates), p[0]), np.full(len(candidates), p[1]),
                                       *candidates.T)[-1]
            top[arm] = {str(radius): association.counts(dist, radius) for radius in RADII}
        results[name] = top
    save(result_name, dict(frozen_before_ais=True, short_transmit_utc=short, domain=notes,
                              local_reference_screen=known, reference=counts, fixed_association=results,
                              unknown_alert_identity=True, precision=None, all_traffic_recall=None,
                              true_false_alert_density=None, formal_confirmation_scored=False))


if __name__ == "__main__":
    score()
