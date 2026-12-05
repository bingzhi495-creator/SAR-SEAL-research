"""Audit exact and proximity-based duplication in the immutable Norway blind replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "norway_06685c_blind_OS_CFAR"
CHART_SOURCE = HERE.parent / "norway_06685c_chart_controls"
CHART_MATCH = HERE.parent / "norway_06685c_blind_chart_match" / "replay_match.py"
EXPECTED_BLIND = "cb51289f9d4272b0f54b5f0acf60b75e8df7b99838e42c02b175db8518fde26a"
AREA = 904.875


def digest(body):
    return sha256(body).hexdigest()


def canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def commit(name, value):
    path = HERE / name
    body = canonical(value)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Use a new isolated directory for non-identical {name}")
    else:
        path.write_bytes(body)
    return digest(body)


def fingerprint(rows):
    return digest(np.asarray(rows, dtype="<f8").tobytes())


def exact_native(raw):
    ordered = sorted(raw, key=lambda q: (-q[0], *q[1:]))
    first = {}
    removed = []
    for row in ordered:
        key = row[1:5]
        if key in first:
            removed.append((first[key], row))
        else:
            first[key] = row
    return list(first.values()), removed


def nearby_candidates(rows):
    if len(rows) < 2:
        return []
    xy = np.asarray([row[5:7] for row in rows])
    pairs = cKDTree(xy).query_pairs(r=500., output_type="ndarray")
    result = []
    for ia, ib in pairs:
        a, b = rows[ia], rows[ib]
        d = float(np.sum((xy[ia] - xy[ib]) ** 2))
        same = a[1] == b[1]
        fold = abs(a[3] - b[3])
        alias = (
            same and d <= 360.**2 and abs(a[2] - b[2]) <= 16
            and min(fold, 64 - fold) <= 1 and abs(a[4] - b[4]) <= 2
        )
        result.append((int(ia), int(ib), d, same, alias))
    return result


def suppress(rows, pairs, radius, cross_only=False, alias_only=False):
    earlier = [[] for _ in rows]
    for a, b, d, same, alias in pairs:
        if d <= radius**2 and (not cross_only or not same) and (not alias_only or alias):
            earlier[b].append(a)
    survivors = set()
    removed = []
    for i, candidates in enumerate(earlier):
        winner = min((j for j in candidates if j in survivors), default=None)
        if winner is None:
            survivors.add(i)
        else:
            removed.append((rows[winner], rows[i]))
    return [r for i, r in enumerate(rows) if i in survivors], removed


def drop_counts(pairs):
    counts = Counter("same_group" if a[1] == b[1] else "cross_group" for a, b in pairs)
    return {"same_group": counts["same_group"], "cross_group": counts["cross_group"]}


def report(rows, removed):
    return dict(
        alerts=len(rows), density_per_km2=len(rows) / AREA,
        retained_by_representative_group=dict(Counter(r[1] for r in rows)),
        additional_removed=len(removed), additional_removed_by_relation=drop_counts(removed),
        retained_array_sha256=fingerprint(rows), representative_removed_pairs_sha256=fingerprint(removed),
    )


def compare_strategies(original, exact, native_drops, full_trace):
    pairs = nearby_candidates(original)
    rules = {
        "original": (original, []),
        "all_240m_control": suppress(original, pairs, 240),
        "all_360m": suppress(original, pairs, 360),
        "all_500m": suppress(original, pairs, 500),
        "cross_group_only_360m": suppress(original, pairs, 360, cross_only=True),
        "cross_group_only_500m": suppress(original, pairs, 500, cross_only=True),
        "same_group_native_overlap_360m": suppress(original, pairs, 360, alias_only=True),
    }
    if rules["all_240m_control"][0] != original:
        raise ValueError("The original spatial suppression failed its exact 240 m control")
    near = {}
    for radius in (240, 360, 500):
        rel = Counter("same_group" if same else "cross_group" for _, _, d, same, _ in pairs if d <= radius**2)
        near[radius] = {"same_group": rel["same_group"], "cross_group": rel["cross_group"]}
    summary = {
        "exact_native_representatives": len(exact),
        "original_exact_native_suppression": report(exact, native_drops),
        "original_following_240m_suppression": report(original, full_trace),
        "nearby_unordered_pairs_before_additional_suppression": near,
        "native_overlap_alias_pairs_before_additional_suppression": sum(alias for _, _, _, _, alias in pairs),
        "rules": {name: report(rows, removed) for name, (rows, removed) in rules.items()},
    }
    return rules, summary


class ReferencesComplete(Exception):
    """Return from the existing detector after the separately committed join."""


def run(source, hist):
    detector = runpy.run_path(str(PRIOR / "detect.py"))
    match = detector["M"]
    own = {}
    transport_changes = []
    verified = {}
    retained_trace = {}
    public_source = detector["S"].SOURCE
    actual_read = public_source.read

    def retry_read(*args, **kwargs):
        return detector["retry"](actual_read, *args, **kwargs)

    def trace_dedup(raw):
        original, counts = detector["dedup"](raw)
        exact, drops = exact_native(raw)
        retraced, removed = suppress(exact, nearby_candidates(exact), 240)
        if original != retraced or len(drops) != counts["identical_native_peak_suppressed"] or len(removed) != counts["spatially_suppressed"]:
            raise ValueError("The traced scores and representative identity do not reproduce the original suppression")
        retained_trace.update(exact=exact, drops=drops, removed=removed)
        return original, counts

    def verify_old(name, live):
        if name not in {"prelock.json", "blind.json"}:
            raise ValueError("Original evidence is strictly read-only")
        body = (PRIOR / name).read_bytes()
        saved_digest = digest(body)
        if name == "prelock.json":
            if body != canonical(live):
                raise ValueError("Holding domain and threshold did not byte-reproduce their original prelock")
        else:
            if saved_digest != EXPECTED_BLIND:
                raise ValueError("The original blind record is no longer the verified version")
            old, new = json.loads(body), json.loads(canonical(live))
            old_receipts = old.pop("geometry_receipts")
            new_receipts = new.pop("geometry_receipts")
            if old != new:
                raise ValueError("The source scan, numerical blind outcomes or anonymous alert commitment changed")
            for a, b in zip(old_receipts, new_receipts, strict=True):
                changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
                if not changed <= {"bytes", "sha256", "http", "content_range"}:
                    raise ValueError("The source inputs or ordered geometry requests changed")
                if changed:
                    transport_changes.append({
                        "url": a["url"], "previous": {k: a.get(k) for k in changed},
                        "live": {k: b.get(k) for k in changed},
                    })
            verified["anonymous_array"] = old["anonymous_blind_alert_commitment"]
        verified[name] = saved_digest
        return saved_digest

    def references(old, geo, data, original, eligible):
        if fingerprint(original) != verified.get("anonymous_array") or len(original) != 2686:
            raise ValueError("Neither reference can be queried before the original exact candidate digest passes")
        rules, summary = compare_strategies(original, retained_trace["exact"], retained_trace["drops"], retained_trace["removed"])
        blind_sha = commit("blind_duplicates.json", dict(
            protocol_sha256=digest((HERE / "PROTOCOL.md").read_bytes()),
            verified_original=verified, area_km2=AREA, original_ground_cells=14478,
            any_reference_queried=False, summary=summary,
        ))
        print("Exact original 2,686-alert commitment and additional blind rules verified. Opening the two public references.", flush=True)
        historic, extent, _ = match["old_regions"](old)
        track, receipt = detector["retry"](match["acquire"], extent)
        _, keys = match["historic_keys"](track, historic, data["packets"])
        if len(keys) != 4:
            raise ValueError("The prior four known AIS tracks did not reproduce")
        with patch.object(sys, "path", sys.path.copy()):
            chart = runpy.run_path(str(CHART_SOURCE / "check_historic_controls.py"))
        chart_join = runpy.run_path(str(CHART_MATCH))
        chart_receipt = json.loads((CHART_SOURCE / "receipt.json").read_bytes())
        marks, labels, groups, raw_chart_receipt = chart_join["load_marks"](chart, chart_receipt, detector, old, eligible)
        by_rule = {}
        with patch.dict(match, {"acquire": lambda region: (track, receipt)}):
            for name, (rows, _) in rules.items():
                ais = detector["assess"](old, geo, data, rows, eligible)
                by_rule[name] = {
                    "known_AIS_references_distinct": ais["current_physically_qualified_known_keys"],
                    "AIS_angularly_eligible_group_counts": ais["prior_reference_eligible_views_by_group"],
                    "AIS": ais["prespecified_distances"],
                    "chart_controls": chart_join["match"](rows, marks),
                }
        own.update(
            blind_duplicates_sha256=blind_sha, successful_reference_queries_after_commit=True,
            fixed_chart_marks=len(marks), fixed_chart_mark_types=labels, fixed_chart_marks_by_group=groups,
            fixed_chart_layer_receipt=raw_chart_receipt, anonymous_AIS_receipt=receipt,
            catalogue_transport_only_changes=transport_changes, reference_associations=by_rule,
            positions_or_score_rows_saved=False, whole_population_truth=None,
        )
        raise ReferencesComplete

    try:
        native = {"dump": verify_old, "dedup": trace_dedup, "assess": references}
        with patch.object(public_source, "read", retry_read), patch.dict(detector["main"].__globals__, native):
            detector["main"](source, hist)
    except ReferencesComplete:
        pass
    if "reference_associations" not in own:
        raise RuntimeError("The separately committed reference join did not complete")
    return own


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_source", type=Path)
    cli.add_argument("ordinary_historical_geometry", type=Path)
    args = cli.parse_args()
    output = run(args.ordinary_source, args.ordinary_historical_geometry)
    print("Post-commit reference join written", commit("reference_comparison.json", output), flush=True)
