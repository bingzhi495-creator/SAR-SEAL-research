"""Compare fixed-candidate penalties from bilateral pre-suppression peak groups."""

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.special import expit

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATER = ("20200824", "20200910")
ARMS = ("ordinary", "axis", "rotated", "isotropic")
MIN_RADIUS, MAX_RADIUS = 140.0, 600.0
MIRROR_ERROR, AXIS_WIDTH = 60.0, 45.0
TEMPERATURE, MAX_DEDUCTION = 0.25, 0.5


def load_study(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def axes_for(day, source, evaluation, later_geometry):
    if day == EARLY[0]:
        prior = json.loads((PUBLIC / "track_axis_center_training/geometry.json").read_text())
        r, c = prior[day]["along_rc_unit"]
        return np.array([[r, c], [-c, r]]), {"source": "public_grd_tie_points"}
    if day == EARLY[1]:
        forward = evaluation.scan.geometry(day)[-2]
    else:
        forward = later_geometry(day)[-2]
    native = source / "later_acquisitions" / day / "private/native"
    vectors = []
    for header in sorted(native.glob("DB_OPENSAR_VD_*.xml")):
        corner = ET.parse(header).getroot().find("ProcessingData/Corner_Coord")
        line, sample, lat, lon = [
            np.fromstring(corner.findtext(name), sep=" ")
            for name in ("SARData_Line", "SARData_Sample", "Latitude", "Longitude")
        ]
        np.testing.assert_array_equal(line - line[0], [0, 0, 511, 511])
        np.testing.assert_array_equal(sample - sample[0], [0, 511, 511, 0])
        x, y = forward.transform(lon, lat)
        p = np.column_stack((-y, x))
        delta = np.stack((p[3] + p[2] - p[0] - p[1], p[1] + p[2] - p[0] - p[3]))
        vectors.append(delta / np.linalg.norm(delta, axis=1, keepdims=True))
    vectors = np.stack(vectors)
    axes = np.median(vectors, axis=0)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(np.sum(vectors * axes, axis=2), -1, 1)))
    separation = float(np.degrees(np.arccos(axes[0] @ axes[1])))
    assert 75 < separation < 105
    assert angle.max() < 10
    return axes, {"source": "public_author_corner_geometry", "headers": len(vectors),
                  "max_per_axis_residual_degrees": angle.max(axis=0).tolist(),
                  "axis_separation_degrees": separation}


def norms(axes):
    return np.column_stack((-axes[:, 1], axes[:, 0]))


def rotate45(axes):
    return axes @ np.array([[1., 1.], [-1., 1.]]) / math.sqrt(2)


def group_features(centers, pool, axes, cutoff):
    center_rc, rc = centers[:, 1:] * 20, pool[:, 1:] * 20
    normal = np.vstack((norms(axes), norms(rotate45(axes))))
    all_neighbors = cKDTree(rc).query_ball_point(center_rc, MAX_RADIUS)
    values = np.zeros((len(centers), 3))
    pairs = np.zeros(len(centers), dtype=int)
    for i, ids in enumerate(all_neighbors):
        ids = np.asarray(ids, dtype=int)
        delta = rc[ids] - center_rc[i]
        use = np.sum(delta * delta, axis=1) >= MIN_RADIUS ** 2
        delta, ids = delta[use], ids[use]
        a, b = np.triu_indices(len(ids), k=1)
        error = delta[a] + delta[b]
        keep = np.sum(error * error, axis=1) <= MIRROR_ERROR ** 2
        a, b = a[keep], b[keep]
        if not len(a):
            continue
        sa, sb = pool[ids[a], 0], pool[ids[b], 0]
        score = np.exp(-np.abs(sa - sb) / TEMPERATURE) * expit(
            (np.minimum(sa, sb) - cutoff) / TEMPERATURE
        )
        near = np.abs(delta @ normal.T) <= AXIS_WIDTH
        aligned = near[a] & near[b]
        values[i] = (score[aligned[:, :2].any(axis=1)].max(initial=0),
                     score[aligned[:, 2:].any(axis=1)].max(initial=0),
                     score.max())
        pairs[i] = len(a)
    assert np.all(values[:, :2] <= values[:, 2:])
    return values, pairs


def direct_checks(centers, pool, axes, cutoff, values, pairs):
    """Enumerate all peaks and both ordered displacements on fixed sampled rows."""
    from itertools import combinations

    rng = np.random.default_rng(1129)
    selected = np.unique(np.concatenate((
        rng.choice(len(centers), min(len(centers), 48), replace=False),
        *[np.flatnonzero(values[:, i] > 0)[:20] for i in range(values.shape[1])],
    )))
    rr = pool[:, 1:] * 20
    axes_rotated = axes @ np.array([[math.cos(math.pi / 4), math.sin(math.pi / 4)],
                                    [-math.sin(math.pi / 4), math.cos(math.pi / 4)]])
    biggest = 0.
    for k in selected:
        expected = np.zeros(3)
        count = 0
        delta = rr - centers[k, 1:] * 20
        ids = [i for i, d in enumerate(np.linalg.norm(delta, axis=1)) if MIN_RADIUS <= d <= MAX_RADIUS]
        for a, b in combinations(ids, 2):
            u, v = delta[a], delta[b]
            if np.linalg.norm(u + v) > MIRROR_ERROR:
                continue
            low, high = sorted((pool[a, 0], pool[b, 0]))
            w = math.exp((low - high) / TEMPERATURE) / (1 + math.exp((cutoff - low) / TEMPERATURE))
            expected[2] = max(expected[2], w)
            for col, tests in enumerate((axes, axes_rotated)):
                if any(max(abs(e[0] * u[1] - e[1] * u[0]),
                           abs(e[0] * v[1] - e[1] * v[0])) <= AXIS_WIDTH for e in tests):
                    expected[col] = max(expected[col], w)
            count += 1
        assert count == pairs[k]
        np.testing.assert_allclose(values[k], expected, rtol=1e-13, atol=1e-15)
        biggest = max(biggest, float(np.max(abs(values[k] - expected))))
    return {"sampled_centers": len(selected), "largest_weight_difference": biggest}


def scope_pool(pool, mask_path):
    rc = pool[:, 1:].astype(int)
    tile = rc // 512 * 512
    keep = np.zeros(len(pool), dtype=bool)
    with np.load(mask_path, allow_pickle=False) as mask:
        for r, c in np.unique(tile, axis=0):
            key = f"{r}_{c}"
            if key not in mask:
                continue
            ids = np.flatnonzero((tile[:, 0] == r) & (tile[:, 1] == c))
            rr, cc = (rc[ids] - (r, c)).T
            keep[ids] = mask[key][rr, cc]
    return pool[keep]


def match_pairs(calls, roles, cutoff, features):
    pos = np.flatnonzero((roles == "tp") & (calls[:, 0] >= cutoff))
    neg = np.flatnonzero((roles == "explicit_nonship") & (calls[:, 0] >= cutoff))
    distance = abs(calls[pos, 0, None] - calls[neg, 0][None, :])
    aligned = distance <= .15
    a, b = linear_sum_assignment(np.where(aligned, distance, 1000.))
    keep = aligned[a, b]
    pos, neg = pos[a[keep]], neg[b[keep]]
    margins = calls[pos, 0] - calls[neg, 0]
    scores = np.column_stack((margins, margins[:, None] -
                              MAX_DEDUCTION * (features[pos] - features[neg])))
    return {"pairs": len(pos), "win": dict(zip(ARMS, np.sum(scores > 1e-10, axis=0).tolist())),
            "tie": dict(zip(ARMS, np.sum(abs(scores) <= 1e-10, axis=0).tolist())),
            "greater_penalty_on_nonship_for_raw_feature":
            dict(zip(ARMS[1:], np.sum(features[pos] < features[neg], axis=0).tolist()))}


def score(calls, values, refs, affine, inverse, scorer):
    inputs = {arm: calls.copy() for arm in ARMS}
    result = {}
    for i, arm in enumerate(ARMS):
        if i:
            inputs[arm][:, 0] -= values[:, i - 1] * MAX_DEDUCTION
        assert np.all(inputs[arm][:, 0] <= calls[:, 0])
        order = np.argsort(-inputs[arm][:, 0], kind="stable")
        result[arm] = scorer.mark(inputs[arm][order], refs, affine, inverse)
        if i == 0:
            np.testing.assert_array_equal(order, np.arange(len(calls)))
    return result


def population(calls, values, pairs, ordinary, cutoff):
    roles = np.array([role for _, role in ordinary])
    above = calls[:, 0] >= cutoff
    report = {"fixed_candidates": len(calls), "original_alert_roles": dict(Counter(roles[above])),
              "centers_with_bilateral_pair": int((pairs > 0).sum()),
              "conditional_pairs": match_pairs(calls, roles, cutoff, values)}
    for i, arm in enumerate(ARMS[1:]):
        report[arm] = {"nonzero": int((values[:, i] > 0).sum()),
                       "nonzero_roles_among_original_alerts":
                       dict(Counter(roles[above & (values[:, i] > 0)])),
                       "deduction_at_least_0.05_roles_among_original_alerts":
                       dict(Counter(roles[above & (MAX_DEDUCTION * values[:, i] >= .05)]))}
    return report


def summarize(marked, ships, area, locks, scorer):
    return {arm: scorer.summaries(sorted(rows, key=lambda row: -row[0]), ships, area,
                                  locks[arm]) for arm, rows in marked.items()}


def append(target, source):
    for arm, rows in source.items():
        target[arm].extend(rows)


def run(data, source, outfile):
    early = load_study(PUBLIC / "candidate_suppression_scale/assess_scale.py", "prior_scale")
    former = early.base
    former.scan.geolibs()
    from assess import common, reference_sets
    expected = json.loads((PUBLIC / "candidate_suppression_scale/thresholds.json").read_text())
    fixed = expected["locks"]["hard240"]
    cutoff = fixed["cal_recall80"]
    early_rows, days = defaultdict(list), {}
    late_rows = {"full": defaultdict(list), "external": defaultdict(list)}
    late_totals = {"full": [0, 0.], "external": [0, 0.]}
    early_totals = [0, 0.]
    locks = None
    for period, dates in (("calibration", EARLY), ("later_development", LATER)):
        for day in dates:
            axes, axis_provenance = axes_for(day, source, former, common)
            domains = days[day] = {"axis": axis_provenance}
            with np.load(data / "candidate_suppression_scale/private" / f"{day}.npz",
                         allow_pickle=False) as bank:
                full, before = (bank[key] for key in ("hard240", "before"))
            domains["pre_suppression_peak_count"] = len(before)
            scopes = {"full": (full, before)}
            if period == "calibration":
                refs_by_scope, aff, inv = early.reference(day)
                refs_by_scope = {"full": refs_by_scope["searchable"]}
            else:
                refs_by_scope, aff, inv = reference_sets(day, data)
                refs_by_scope = {k: refs_by_scope[k + "_supported"] for k in ("full", "external")}
                from assess import HERE as reference_home
                with np.load(data / "dense_identity_heads" / f"{day}_sub_calls.npz",
                             allow_pickle=False) as site:
                    external = site["ordinary"]
                ext_pool = scope_pool(before, data / reference_home.name / f"{day}_domain.npz")
                scopes["external"] = (external, ext_pool)
            for scope, (calls, pool) in scopes.items():
                keys = {tuple(row[1:]): row[0] for row in pool}
                assert len(keys) == len(pool)
                assert all(keys.get(tuple(row[1:])) == row[0] for row in calls)
                refs, area = refs_by_scope[scope]
                ships = sum(role == "ship" for role, _ in refs)
                values, pairs = group_features(calls, pool, axes, cutoff)
                marked = score(calls, values, refs, aff, inv, former)
                row = {"area_km2": area, "ships": ships, "neighbors": len(pool),
                       "verification": direct_checks(calls, pool, axes, cutoff, values, pairs),
                       "population": population(calls, values, pairs, marked["ordinary"], cutoff)}
                domains[scope] = row
                if period == "calibration":
                    target, totals = early_rows, early_totals
                else:
                    target, totals = late_rows[scope], late_totals[scope]
                    row["results"] = summarize(marked, ships, area, locks, former)
                append(target, marked)
                totals[0] += ships
                totals[1] += area
            print(period, day, [len(v[0]) for v in scopes.values()], flush=True)
        if period == "calibration":
            locks = {}
            for arm, rows in early_rows.items():
                levels, _, _ = former.perf(sorted(rows, key=lambda row: -row[0]), *early_totals)
                locks[arm] = {"original_recall80": cutoff, **levels}
            for key, value in fixed.items():
                assert locks["ordinary"][key] == value
    combined = {scope: summarize(late_rows[scope], *late_totals[scope], locks, former)
                for scope in late_rows}
    def verify_original(scope, reports, expected_tp, expected_extra):
        old = reports[scope]["ordinary"]["locked"]["original_recall80"]
        assert (old["tp"], old["fp"]) == (expected_tp, expected_extra)
    verify_original("full", combined, 136, 631)
    verify_original("external", combined, 27, 59)
    result = {"locks_from_July_only": locks,
              "predetermined_parameters": {"minimum_radius_m": MIN_RADIUS, "maximum_radius_m": MAX_RADIUS,
                  "mirror_error_m": MIRROR_ERROR, "axis_width_m": AXIS_WIDTH,
                  "logit_temperature": TEMPERATURE, "maximum_deduction": MAX_DEDUCTION},
              "late_scope_totals": late_totals, "calendar": days, "combined_development": combined,
              "calibration": summarize(early_rows, *early_totals, locks, former),
              "formal_confirmation": "unscored"}
    outfile.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=HERE / "results.json")
    args = cli.parse_args()
    os.environ.setdefault("SAR_RD_RESEARCH_ROOT", str(args.source))
    run(args.data, args.source, args.output)
