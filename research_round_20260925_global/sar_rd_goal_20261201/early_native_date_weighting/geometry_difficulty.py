"""Audit geometry and reference provenance in the admitted early RD bank."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC / "early_native_candidate_pool"
sys.path.insert(0, str(PARENT))
BRIGHTNESS = {"true_phase": 1, "reverse_phase": 2, "incoherent": 3}
ANGLE_LIMIT = 1.0
RD_LIMIT = .15


@lru_cache(maxsize=12)
def incidence_grid(path):
    from rc_geolocation import _epoch

    groups = defaultdict(list)
    for point in ET.parse(path).getroot().findall(".//geolocationGridPoint"):
        groups[int(point.findtext("line"))].append(point)
    time, values, pixels = [], [], None
    for _, line in sorted(groups.items()):
        line.sort(key=lambda point: int(point.findtext("pixel")))
        cols = [int(point.findtext("pixel")) for point in line]
        if pixels is not None and cols != pixels:
            raise ValueError("Expected a rectangular SAFE incidence grid")
        pixels = cols
        time.append(np.mean([_epoch(point, "azimuthTime") for point in line]))
        values.append([float(point.findtext("incidenceAngle")) for point in line])
    return RegularGridInterpolator((time, pixels), values, bounds_error=False, fill_value=None)


def admitted_references(path, product, water, lon, lat, expected_ship):
    from build_source_event_map import collapse
    from score_ground import xyz
    from shapely.geometry import Point

    grouped = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for obj in csv.DictReader(stream):
            if obj["SLC_product_identifier"] == product:
                grouped[obj["detect_id"]].append(obj)
    positions, records = [], []
    for rows in grouped.values():
        x, y = float(rows[0]["detect_lon"]), float(rows[0]["detect_lat"])
        if not water.covers(Point(x, y)):
            continue
        event, ambiguous = collapse(rows)
        assert not ambiguous
        positions.append(xyz(y, x))
        records.append(event)
    queries = cKDTree(np.stack(positions)).query_ball_point(xyz(lat, lon).T, 200.)
    assert all(len(ref) == 1 for ref in queries)
    ids = [ref[0] for ref in queries]
    assert len(set(ids)) == len(ids)
    match = [records[index] for index in ids]
    assert all(event["confidence"] in ("HIGH", "MEDIUM") for event in match)
    assert all(event["is_vessel"] is bool(y) for event, y in zip(match, expected_ship, strict=True))
    return match


def ordered_candidate_inputs(project):
    import build
    from extra_vv import membership
    from restore_vv import selections

    all_charts = membership(project)
    roster = selections(project, all_charts)
    source = {}
    for day, ids in roster.items():
        _, signal = build.folders(project, day)
        shapes = build.scan.read(signal / "native_shapes.json")
        source[day] = {}
        for key in shapes:
            if key in ids:
                date, _, path, measured_shape, _ = all_charts[key]
                assert day == date and shapes[key] == measured_shape
                beam = int(ET.parse(path).getroot().findtext("SARData/SLCSwath"))
                source[day][key] = beam, measured_shape[0], None, None, path
    return source


def geometry_and_source(data, project, day, source):
    import build

    base, _, _, _ = build.scan.setup(project)
    sys.path.insert(0, str(PUBLIC / "west_complete_rd_fallback"))
    from extract_native import choose_native_crops

    geom, _ = build.folders(project, day)
    product = build.scan.read(geom / "private/selection.json")["product"]
    _, _, water, _, grid, _, forward, inverse = build.location(project, day, base)
    affine = grid * base.scan.geolibs()[0].scale(2)

    def locate(_, points):
        xy = np.column_stack(affine * (points[:, 1] + .5, points[:, 0] + .5))
        lon, lat = inverse.transform(*xy.T)
        return xy, lon, lat, forward

    bank = data / PARENT.name / f"{day}_train.npz"
    with np.load(bank, allow_pickle=False) as archive:
        calls, contrasts, ships, nominal = [archive[key] for key in ("calls", "features", "is_ship", "nominal")]
    points = calls[:, 1:].astype(int)
    _, lon, lat, _ = locate(day, points)
    chosen, lookups = choose_native_crops(day, points, source[day], locate=locate)
    assert len(chosen) == len(calls) and all(crop[2] == 256 for crop in chosen.values())
    assert all(not nominal[i] or crop[4] for i, crop in chosen.items())

    beams, angles = np.zeros(len(calls), dtype=int), np.zeros(len(calls))
    for i, (key, (_, row, col), _, _, _) in chosen.items():
        geo = lookups[key][1][0]
        beams[i] = source[day][key][0]
        times = geo.first_time + row * geo.line_interval
        slant_pixel = geo.first_sample - 1 + col
        angles[i] = incidence_grid(geo.safe_path)((times, slant_pixel)).item()
    assert np.isfinite(angles).all() and ((angles > 20) & (angles < 50)).all()

    matched = admitted_references(geom / "private/source.csv", product, water, lon, lat, ships)
    origins = np.array([item["source"] or "mixed_or_missing" for item in matched])
    confidence = np.array([item["confidence"] for item in matched])
    field = "xView3_shoreline_distance_from_shore_km"
    coast_km = np.array([item[field] if item[field] is not None else np.nan for item in matched], dtype=float)
    return dict(angles=angles, beams=beams, ships=ships, nominal=nominal, contrasts=contrasts, score=calls[:, 0],
                origins=origins, confidence=confidence, coast_km=coast_km)


def class_counts(ships):
    return dict(ship=int(ships.sum()), explicit_nonship=int((~ships).sum()))


def compare_features(bank, index):
    from scipy.stats import rankdata

    labels = bank["ships"][index]
    counts = class_counts(labels)
    first, second = counts.values()
    result = {}
    for arm, column in BRIGHTNESS.items():
        values = bank["contrasts"][index, column]
        result[arm] = (float((rankdata(values)[labels].sum() - first * (first + 1) / 2) / (first * second))
                       if first and second else None)
    return dict(counts=counts, auc=result)


def assign(first, second, left, right, same_source, match_score):
    if not len(left) or not len(right):
        return np.empty((0, 2), dtype=int)
    left_matrix = left[:, None]
    angular_gap = np.abs(first["angles"][left_matrix] - second["angles"][right])
    rd_gap = np.abs(first["score"][left_matrix] - second["score"][right])
    permitted = ((first["beams"][left_matrix] == second["beams"][right])
                 & (first["nominal"][left_matrix] == second["nominal"][right])
                 & (angular_gap <= ANGLE_LIMIT))
    if same_source:
        permitted &= first["origins"][left_matrix] == second["origins"][right]
    if match_score:
        permitted &= rd_gap <= RD_LIMIT
    cost = np.where(permitted, angular_gap / ANGLE_LIMIT + (rd_gap / RD_LIMIT if match_score else 0.), 1e6)
    ii, jj = linear_sum_assignment(cost)
    keep = permitted[ii, jj]
    return np.column_stack((left[ii[keep]], right[jj[keep]]))


def matched_rank(bank, same_source, match_score):
    pairs = assign(bank, bank, np.flatnonzero(bank["ships"]), np.flatnonzero(~bank["ships"]),
                   same_source, match_score)
    assert len(np.unique(pairs)) == pairs.size
    return dict(pairs=len(pairs), rank={
        arm: dict(wins=int((delta > 0).sum()), ties=int((delta == 0).sum()))
        for arm, column in BRIGHTNESS.items()
        for delta in (bank["contrasts"][pairs[:, 0], column] - bank["contrasts"][pairs[:, 1], column],)
    })


def summarize(bank):
    strata = {}
    for label, name in ((True, "ship"), (False, "explicit_nonship")):
        use = bank["ships"] == label
        valid = use & np.isfinite(bank["coast_km"])
        strata[name] = dict(count=int(use.sum()), nominal=int(bank["nominal"][use].sum()),
                            reference_source=dict(Counter(bank["origins"][use])),
                            confidence=dict(Counter(bank["confidence"][use])),
                            swath_counts={str(k): int(v) for k, v in Counter(bank["beams"][use]).items()},
                            median_incidence_deg=round(float(np.median(bank["angles"][use])), 3) if use.any() else None,
                            shoreline_distance_present=int(valid.sum()),
                            near_shore_within_2_km=int((bank["coast_km"][valid] <= 2.).sum()))
    return dict(classes=strata, all=compare_features(bank, np.ones(len(bank["ships"]), dtype=bool)),
                nominal_only=compare_features(bank, bank["nominal"]),
                manual_only=compare_features(bank, bank["origins"] == "manual"),
                geometry_matched_rank=matched_rank(bank, False, False),
                geometry_score_matched_rank=matched_rank(bank, False, True),
                geometry_score_and_provenance_matched_rank=matched_rank(bank, True, True))


def cross_date(first, second, same_source, match_score):
    pairs = np.concatenate([
        assign(first, second, np.flatnonzero(first["ships"] == label), np.flatnonzero(second["ships"] == label),
               same_source, match_score)
        for label in (False, True)
    ])
    left, right = pairs.T
    assert len(np.unique(left)) == len(left) and len(np.unique(right)) == len(right)
    np.testing.assert_array_equal(first["ships"][left], second["ships"][right])
    return dict(may11=compare_features(first, left), may14=compare_features(second, right))


def audit(data, project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project), str(project / "early_dual_inputs"), str(project / "power_rd_projection")]
    source = ordered_candidate_inputs(project)
    banks = {day: geometry_and_source(data, project, day, source) for day in source}
    one, two = banks["20200511"], banks["20200514"]
    return dict(design=dict(incidence_caliper_deg=ANGLE_LIMIT, optional_score_caliper=RD_LIMIT,
                            exact_swath=True, exact_nominal=True,
                            sources_are_reference_provenance_not_object_subtypes=True,
                            scope="early known class candidates with 13-point native support"),
                date={day: summarize(bank) for day, bank in banks.items()},
                cross_may_nominal_swath_incidence=dict(
                    without_rd_or_source_matching=cross_date(one, two, False, False),
                    with_rd=cross_date(one, two, False, True),
                    with_rd_and_same_reference_source=cross_date(one, two, True, True)),
                formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    report = audit(args.data, args.project)
    (HERE / "geometry_difficulty.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
