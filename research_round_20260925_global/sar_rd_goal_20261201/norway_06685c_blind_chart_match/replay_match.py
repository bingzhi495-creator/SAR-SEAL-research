"""Verify the prior blind alert commitment and then join dated navigation marks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
BLIND = HERE.parent / "norway_06685c_blind_OS_CFAR"
CHART = HERE.parent / "norway_06685c_chart_controls"
RADII = (120, 200, 240)
EXPECTED_BLIND_JSON = "cb51289f9d4272b0f54b5f0acf60b75e8df7b99838e42c02b175db8518fde26a"


def digest(body):
    return sha256(body).hexdigest()


def canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8")


def load_marks(chart, chart_receipt, module, historical_geometry, eligible):
    old, _, _ = module["M"]["old_regions"](historical_geometry)
    old_union = unary_union(list(old.values()))
    layer = next(e for e in chart["LAYERS"] if e[0] == "fixed_marks")
    _, (rows, official) = module["retry"](
        chart["map_query"], layer, chart_receipt["bounded_public_map_query_extent"]
    )
    marks = []
    for attrs, point in rows:
        if not chart["historic_types"](attrs)["operational_record_and_historical_timestamp_no_validity_conflict"]:
            continue
        if point.geom_type != "Point":
            raise ValueError("Fixed navigation mark geometry must be a point")
        p = module["M"]["TO_GRID"].transform(point.x, point.y)
        if not old_union.intersects(Point(*p)):
            continue
        cell = module["M"]["cell_at"](p, module["SCALE"])
        groups = frozenset(g for g, cells in eligible.items() if cell in cells)
        if groups:
            marks.append((attrs["klasse"], p, groups))
    by_type = dict(Counter(label for label, _, _ in marks))
    by_group = {g: sum(g in groups for _, _, groups in marks) for g in eligible}
    if (len(marks), len({p for _, p, _ in marks}), by_type, by_group) != (
        7, 7, {"SG - Stang": 5, "VA - Varde": 2}, {30: 2, 33: 5}
    ):
        raise ValueError("The seven distinct qualifying dated chart controls did not reproduce")
    return marks, by_type, by_group, official


def match(alerts, marks):
    distances = np.full((len(alerts), len(marks)), np.inf)
    for i, (_, group, _, _, _, x, y) in enumerate(alerts):
        for j, (_, p, groups) in enumerate(marks):
            if group in groups:
                distances[i, j] = np.hypot(x - p[0], y - p[1])
    results = {}
    for radius in RADII:
        nearby = distances <= radius
        alert_ids, mark_ids = linear_sum_assignment(np.where(nearby, distances, 1_000_000.))
        accepted = nearby[alert_ids, mark_ids]
        assigned = distances[alert_ids[accepted], mark_ids[accepted]]
        results[radius] = {
            "distinct_alerts_near_any_eligible_dated_mark": int(nearby.any(axis=1).sum()),
            "distinct_marks_near_any_eligible_alert": int(nearby.any(axis=0).sum()),
            "fixed_marks_with_no_eligible_nearby_alert": int((~nearby.any(axis=0)).sum()),
            "candidate_mark_pairs_within_radius": int(nearby.sum()),
            "one_to_one_pairs": int(assigned.size),
            "matched_projected_distance_min_max_m": [float(assigned.min()), float(assigned.max())] if assigned.size else None,
        }
    return results


class ChartJoinComplete(Exception):
    """Stop the original CLI immediately after the post-commit chart hook."""


def replay(ordinary_source, historical_geometry):
    module = runpy.run_path(str(BLIND / "detect.py"))
    verified = {}
    result = {}
    geometry_receipt_changes = []
    public_source = module["S"].SOURCE
    original_public_read = public_source.read

    def public_read_with_retry(*args, **kwargs):
        return module["retry"](original_public_read, *args, **kwargs)

    def guard(name, value):
        if name not in ("prelock.json", "blind.json"):
            raise ValueError("The chart comparison has read-only access to the blind records")
        expected = (BLIND / name).read_bytes()
        rendered = canonical(value)
        if name == "prelock.json":
            if rendered != expected:
                raise ValueError("Reconstructed prelock does not byte-reproduce the prior record")
        else:
            if digest(expected) != EXPECTED_BLIND_JSON:
                raise ValueError("The original blind record does not match its verified SHA-256")
            prior = json.loads(expected)
            value = json.loads(rendered)
            changed = sorted(k for k in set(prior) | set(value) if prior.get(k) != value.get(k))
            numeric = [k for k in changed if k != "geometry_receipts"]
            if numeric:
                raise ValueError(f"Reconstructed immutable blind fields differ: {numeric}")
            for old, new in zip(prior["geometry_receipts"], value["geometry_receipts"], strict=True):
                fields = [k for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
                if not fields:
                    continue
                if not set(fields) <= {"bytes", "sha256", "http", "content_range"}:
                    raise ValueError("Replayed geometry source list or input selectors differ")
                geometry_receipt_changes.append({
                    "url": old["url"], "older": {f: old.get(f) for f in fields},
                    "new": {f: new.get(f) for f in fields},
                })
            result["reconstructed_blind_record_sha256"] = digest(rendered)
            result["prior_blind_record_immutable_fields_reproduced"] = True
        verified[name] = digest(expected)
        return verified[name]

    def compare(old, geometry, data, alerts, eligible):
        if set(verified) != {"prelock.json", "blind.json"}:
            raise ValueError("Neither marks nor their positions can be opened before the blind gate")
        original = json.loads((BLIND / "blind.json").read_bytes())
        alert_sha = digest(np.asarray(alerts, dtype="<f8").tobytes())
        if alert_sha != original["anonymous_blind_alert_commitment"] or len(alerts) != 2686:
            raise ValueError("The actual alert payload does not exactly reproduce the blind commitment")
        print("Prior 2,686-alert commitment and immutable run fields verified. Opening fixed chart layer.", flush=True)
        baseline_receipt = (CHART / "receipt.json").read_bytes()
        chart_receipt = json.loads(baseline_receipt)
        with patch.object(sys, "path", sys.path.copy()):
            chart = runpy.run_path(str(CHART / "check_historic_controls.py"))
        marks, by_type, by_group, official = load_marks(chart, chart_receipt, module, old, eligible)
        result.update(
            protocol_sha256=digest((HERE / "PROTOCOL.md").read_bytes()),
            replay_gate_amendment_sha256=digest((HERE / "REPLAY_GATE_AMENDMENT.md").read_bytes()),
            original_detector_sha256=digest((BLIND / "detect.py").read_bytes()),
            original_verified_record_sha256=verified,
            original_prelock_reproduced_byte_for_byte=True,
            public_geometry_receipt_changes=geometry_receipt_changes,
            matching_anonymous_blind_alert_commitment=alert_sha,
            fixed_mark_baseline_receipt_sha256=digest(baseline_receipt),
            fixed_chart_layer_fresh_receipt=official,
            fixed_chart_layer_byte_identical_to_baseline=(
                official == chart_receipt["official_chart_and_farm_registry"]["fixed_marks"]["source"]
            ),
            actual_blind_alerts=len(alerts), surveyed_conditional_area_km2=original["full_search_area_km2"],
            eligible_fixed_mark_type_counts=by_type, fixed_mark_counts_by_eligible_group=by_group,
            dated_fixed_marks=len(marks), nearby_alerts_by_projected_distance_m=match(alerts, marks),
            freshest_chart_query_after_verified_replay=True, AIS_reference_opened=False,
            public_fixed_mark_points_or_alert_positions_saved=False,
            ship_labels_and_actual_false_alarm_rate=None,
        )
        raise ChartJoinComplete

    try:
        with patch.object(public_source, "read", public_read_with_retry):
            with patch.dict(module["main"].__globals__, {"dump": guard, "assess": compare}):
                module["main"](ordinary_source, historical_geometry)
    except ChartJoinComplete:
        pass
    if "nearby_alerts_by_projected_distance_m" not in result:
        raise RuntimeError("The post-commit official chart join did not execute")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_source", type=Path)
    parser.add_argument("ordinary_historical_geometry", type=Path)
    args = parser.parse_args()
    output = HERE / "chart_join.json"
    new = canonical(replay(args.ordinary_source, args.ordinary_historical_geometry))
    if output.exists():
        if output.read_bytes() != new:
            raise ValueError("Fresh query changed the existing readout; use a separate replay directory")
    else:
        output.write_bytes(new)
    print(new.decode("utf8"), flush=True)
