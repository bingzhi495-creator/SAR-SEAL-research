"""Audit July capacity and fallback for a post-phase proximity check."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "echo_native_confirmation"))
import confirm_native as native

EARLY = ("20200719", "20200724")
RADII = (100, 200, 400)


def locations(calls, aff, inverse):
    from score_ground import xyz

    lon, lat = inverse.transform(*(aff * (calls[:, 2] + .5, calls[:, 1] + .5)))
    return xyz(lat, lon).T


def exact_ship_capacity(calls, refs, aff, inverse):
    ships = np.stack([point for role, point in refs if role == "ship"])
    adjacent = cKDTree(ships).query_ball_point(locations(calls, aff, inverse), 200.)
    columns = np.array([ship for nearby in adjacent for ship in nearby], dtype=int)
    rows = np.repeat(np.arange(len(calls)), [len(nearby) for nearby in adjacent])
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)),
                       shape=(len(calls), len(ships)))
    match = maximum_bipartite_matching(graph, perm_type="column")
    assert (match[match >= 0] < len(ships)).all()
    return int((match >= 0).sum())


def focal_distance(day, calls, aff, inv, data):
    _, _, old_aff, old_inv, _, peaks, mask, offset = (
        native.echo.prior_route.scope_inputs(day, "cal", data))
    assert old_aff == aff and old_inv.source_crs == inv.source_crs
    position = calls[:, 1:].astype(int) - offset
    inside = ((position >= 0) & (position < mask.shape)).all(1)
    available = np.zeros(len(calls), dtype=bool)
    row, col = position[inside].T
    available[inside] = mask[row, col]
    locked = native.get(PUBLIC / "paired_dense_teacher" / "thresholds.json")
    peak_cut = locked["locks"]["focused_teacher"]["cal_recall80"]
    accepted_peaks = peaks[peaks[:, 0] >= peak_cut]
    distance, _ = cKDTree(locations(accepted_peaks, aff, inv)).query(locations(calls, aff, inv))
    return available, distance


def counts(rows):
    totals = Counter(role for _, role in rows)
    return dict(tp=totals["tp"], explicit_nonship=totals["explicit_nonship"],
                unmatched=totals["unmatched"], duplicate=totals["duplicate"],
                ignored=totals["ignored"])


def run(data, project):
    import torch

    torch.set_num_threads(6)
    scorer, old, route, _ = native.prepare(data, project)
    source = native.july.bootstrap(project)
    networks, device = native.july.weights(source, data)
    stages = {day: native.raw_entry(
        day, native.older_one(day, data, source, networks, device, old), route,
        measure=day == "20200724") for day in EARLY}
    fit, _ = native.fit_early(stages["20200724"], scorer)
    phase_column = native.phase.ARMS.index("phase256")
    phase_gate = fit["phase256"]["gate"]
    by_day = {}
    for day, stage in stages.items():
        calls, refs, area, aff, inv, measurements, phase_ok, _, _, _ = stage
        focus_ok, distance = focal_distance(day, calls, aff, inv, data)
        phases = ~phase_ok | (measurements[:, phase_column] >= phase_gate)
        by_group = {}
        for group, cut in route.items():
            routed = calls[:, 0] >= cut
            baseline = routed & phases
            supports = {"focus_only_required": focus_ok,
                        "both_modalities_required": focus_ok & phase_ok}
            measurements_by_radius = {}
            for name, support in supports.items():
                measurements_by_radius[name] = {}
                for radius in RADII:
                    keep = baseline & (~support | (distance <= radius))
                    np.testing.assert_array_equal(keep[~support], baseline[~support])
                    measurements_by_radius[name][str(radius)] = counts(
                        scorer.mark(calls[keep], refs, aff, inv))
            by_group[group] = dict(
                candidate_count=int(routed.sum()),
                phase_support=int((routed & phase_ok).sum()),
                focus_support=int((routed & focus_ok).sum()),
                both_support=int((routed & phase_ok & focus_ok).sum()),
                anchors=scorer.mark(calls[routed], refs, aff, inv),
                anchors_200m_ship_capacity=exact_ship_capacity(calls[routed], refs, aff, inv),
                phase=scorer.mark(calls[baseline], refs, aff, inv),
                phase_200m_ship_capacity=exact_ship_capacity(calls[baseline], refs, aff, inv),
                phase_then_focus=measurements_by_radius)
            for name in ("anchors", "phase"):
                by_group[group][name] = counts(by_group[group][name])
        by_day[day] = dict(reference_ships=sum(role == "ship" for role, _ in refs),
                           area_km2=area, groups=by_group)
    reference_count = sum(entry["reference_ships"] for entry in by_day.values())
    assert reference_count == 88
    pooled = {}
    for group in route:
        group_entries = [entry["groups"][group] for entry in by_day.values()]
        pooled[group] = {name: sum(entry[name] for entry in group_entries)
                         for name in ("anchors_200m_ship_capacity", "phase_200m_ship_capacity")}
        pooled[group].update(
            anchors_tp=sum(row["anchors"]["tp"] for row in group_entries),
            phase_tp=sum(row["phase"]["tp"] for row in group_entries))
    return dict(reference_ships=reference_count, recall80_minimum=71, per_day=by_day,
                pooled=pooled, late_development_data_read=False, formal_confirmation_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    result = run(args.data, args.project)
    (HERE / "cal_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["pooled"], indent=2))
