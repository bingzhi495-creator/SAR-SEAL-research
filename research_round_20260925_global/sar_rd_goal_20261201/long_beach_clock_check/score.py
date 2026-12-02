"""Join already locked time windows to an independently verified official AIS day."""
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

from measure import COUNTIES, DATA, EPSG, HERE, INTAKE, LABELS, PUBLIC, SECOND, save, water

sys.path[:0] = [str(PUBLIC / "newark_phase_history"), str(PUBLIC / "newark_jan28_reference")]
import association
from day_points import scan_for_score

GATES = (20, 50, 120)
GEOD = Geod(ellps="WGS84")


def locked():
    receipt = json.loads((HERE / "lock.json").read_bytes())
    assert receipt["search_masks_identical"] and not receipt["ais_locations_read_before_lock"]
    domains, scenes = [], {}
    association.HERE, association.DATA = HERE, DATA
    for name in LABELS:
        saved = DATA / name
        expected = receipt["blind_hashes"][name]
        association.LOCKS = {11: (name, f"blind_{name}.json", expected)}
        assert expected == sha256((saved / "water_blind.npz").read_bytes()).hexdigest()
        with np.load(saved / "plane_cache.npz", allow_pickle=False) as v:
            axes = v["xyz"], v["basis"], float(v["spacing"])
        mask, polygon, alerts, _, _ = association.mesh(11, EPSG, axes)
        domains.append((mask, polygon))
        scenes[name] = {arm: association.project(xy, EPSG, 4326) if len(xy) else xy
                        for arm, xy in alerts.items()}
    mask, first = domains[0]
    for other, polygon in domains[1:]:
        np.testing.assert_array_equal(other, mask)
        assert first.equals_exact(polygon, 1e-9)
    for arm in scenes[LABELS[0]]:
        if arm.startswith("focused__"):
            for name in LABELS[1:]:
                np.testing.assert_array_equal(scenes[name][arm], scenes[LABELS[0]][arm])
    common = shapely.from_geojson((INTAKE / "newark" / "common_geometry.geojson").read_text(encoding="utf-8"))
    wet, _ = water.water_mask(DATA.parent / "long_beach_first_blind", COUNTIES)
    to_utm = Transformer.from_crs(4326, EPSG, always_xy=True).transform
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True).transform
    projected = transform(to_utm, shapely.segmentize(common, .0001))
    wet_utm = transform(Transformer.from_crs(4269, EPSG, always_xy=True).transform,
                        shapely.segmentize(wet.intersection(common.buffer(.01)), .0001))
    valid = wet_utm.intersection(projected).intersection(first)
    for fields in scenes.values():
        for ll in fields.values():
            if len(ll):
                assert shapely.intersects_xy(valid, *association.project(ll, 4326, EPSG).T).all()
    polygon_ll = transform(to_ll, valid)
    area = sum(abs(GEOD.geometry_area_perimeter(orient(part, sign=1))[0])
               for part in shapely.get_parts(polygon_ll) if part.geom_type == "Polygon") / 1e6
    return common, first, wet_utm, scenes, dict(searched_km2=area, cells=int(mask.sum()),
                                               focused_alarm_arrays_identical=True)


def prepare(track_rows):
    stable, contradictory = [], 0
    for track in track_rows.values():
        labels = {row[3] for row in track}
        if len(labels) != 1 or "unconfirmed" in labels:
            continue
        stamps = np.asarray(sorted({r[0] for r in track}))
        if len(stamps) != len(track):
            contradictory += 1
            continue
        points = np.asarray([r[1:3] for r in sorted(track)])
        stable.append((stamps, points, next(iter(labels))))
    return stable, contradictory


def groups(tracks, clock):
    first, mid, last = clock
    out = {"direct_short": []} | {f"bracket{n}": [] for n in (60, 120)}
    for t, ll, _ in tracks:
        direct = np.flatnonzero((t >= first) & (t <= last))
        if len(direct):
            out["direct_short"].append(ll[direct[np.argmin(abs(t[direct] - mid))]])
        index = int(np.searchsorted(t, mid))
        if 0 < index < len(t):
            lo, hi = t[index - 1:index + 1]
            for n in (60, 120):
                if max(mid - lo, hi - mid) <= n:
                    out[f"bracket{n}"].append(((hi - mid) * ll[index - 1] + (mid - lo) * ll[index]) / (hi - lo))
    return out


def compare(points, common, searched, wet, alarms):
    inside = np.asarray([p for p in points if common.covers(Point(p))]).reshape(-1, 2)
    xy = association.project(inside, 4326, EPSG) if len(inside) else inside
    water_only = shapely.intersects_xy(wet, *xy.T)
    targets = inside[water_only & shapely.intersects_xy(searched, *xy.T)]
    summary = {}
    for name, field in alarms.items():
        dist = np.empty((len(targets), len(field)))
        for i, xy in enumerate(targets):
            if len(field):
                dist[i] = GEOD.inv(np.full(len(field), xy[0]), np.full(len(field), xy[1]), *field.T)[-1]
        nearest = dist.min(axis=1) if dist.size else np.array([])
        summary[name] = dict(alarms=len(field),
                             matched={str(g): association.counts(dist, g)["matched"] for g in GATES},
                             min_median_max_nearest_m=np.quantile(nearest, (0., .5, 1.)).tolist()
                             if len(nearest) else None)
    return dict(common=len(inside), mapped_water=int(water_only.sum()), searched=len(targets),
                arms=summary)


def score():
    common, searched, wet, scenes, area = locked()
    timing = json.loads((HERE / "timing.json").read_bytes())["windows"]
    windows = {k: tuple(datetime.fromisoformat(t).timestamp() for t in v["first_mid_last_utc"])
               for k, v in timing.items()}
    rows, input_receipt = scan_for_score(None, common, windows["provider"][1], association.source.category)
    tracks, conflicts = prepare(rows)
    targets = {}
    for label, clock in zip(LABELS[1:], SECOND, strict=True):
        exact = clock.timestamp()
        assert windows[label][0] <= exact <= windows[label][2]
        selected = [p[i] for t, p, kind in tracks if kind == "cargo" for i in np.flatnonzero(t == exact)]
        targets[label] = {name: compare(selected, common, searched, wet, fields)
                          for name, fields in scenes.items()}
    window_specific = {}
    for name, clock in windows.items():
        window_specific[name] = {rule: compare(points, common, searched, wet, scenes[name])
                                 for rule, points in groups(tracks, clock).items()}
    index = {name: np.arange(v["first_vector"], v["first_vector"] + v["pulses"]) for name, v in timing.items()}
    overlap = {a: {b: len(np.intersect1d(index[a], index[b])) for b in LABELS} for a in LABELS}
    save("results.json", dict(frozen_before_location_use=True, common_area=area,
                              fixed_cargo_reference_by_second=targets, window_specific_all_selected_civil=window_specific,
                              anonymous_stable_local_tracks=len(tracks), contradictory_local_tracks=conflicts,
                              verified_official_day_replay=input_receipt, shared_pulses=overlap,
                              precision=None, true_false_alert_density=None, all_traffic_recall=None,
                              formal_confirmation_scored=False))
    print("Official day verified, results saved", flush=True)


if __name__ == "__main__":
    score()
