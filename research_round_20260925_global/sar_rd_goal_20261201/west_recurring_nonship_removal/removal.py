"""Retrospective removal of paired explicit nonship alarms in ordinary West data."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
RECURRENCE = PUBLIC / "west_common_water_nonship_recurrence"
sys.path.insert(0, str(RECURRENCE))
import recurrence
from audit import inverse_utm


AREA_KM2 = 3207.8956
TARGET_SHIPS = 132
AREA_BUDGET = 3
EXTRA_ROLES = ("explicit_nonship", "unmatched", "duplicate")


@dataclass(frozen=True)
class Day:
    candidates: np.ndarray
    locations: np.ndarray
    roles: np.ndarray
    refs: list
    support: object


def original_inputs(data, project):
    """Load the published high-recall prefix, with date-local roles rechecked."""
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    archive = recurrence.archive
    locks = archive.read(PUBLIC / "paired_dense_teacher" / "thresholds.json")["locks"]["ordinary"]
    frames = {}
    for day in recurrence.DATES:
        calls, xy, roles, _, origin = archive.current_calls(data, project, day, locks, mark_scene)
        truth = archive.references(project, data, day, origin)["full"]
        frames[day] = Day(calls, xy, roles, truth, archive.mask_query(data, day, origin))
    return frames, locks


def paired_nonship_rows(frames):
    """Return ephemeral integer row arrays within each archived high-prefix bank."""
    a, b = recurrence.DATES
    left, right = frames[a], frames[b]
    picked = [np.flatnonzero((day.roles == "explicit_nonship") & other.support(day.locations))
              for day, other in ((left, right), (right, left))]
    xy_a, xy_b = [day.locations[ids] for day, ids in zip((left, right), picked, strict=True)]
    _, geometries = recurrence.cross_neighbors(xy_a, xy_b, recurrence.REFERENCE_PAIR_METRES)

    references = [recurrence.projected_reference(day.refs) for day in (left, right)]
    refs_a, refs_b = [xy[roles == "nonship"] for xy, roles in references]
    link_a = recurrence.unique_local_reference(xy_a, refs_a)
    link_b = recurrence.unique_local_reference(xy_b, refs_b)
    reference_a_is_shared = right.support(refs_a)
    reference_b_is_shared = left.support(refs_b)
    _, reference_pairs = recurrence.cross_neighbors(refs_a, refs_b, recurrence.REFERENCE_PAIR_METRES)
    valid_refs = {(i, j) for i, j in reference_pairs if reference_a_is_shared[i] and reference_b_is_shared[j]}
    grounded = [(i, j) for i, j in geometries if (link_a[i], link_b[j]) in valid_refs]

    previous = recurrence.archive.read(RECURRENCE / "results.json")[
        "high_recall_nonship_reference_concordance"]["50"]
    expected = dict(unique_refs=previous["refs_also_mutually_unique_within_50m"],
                    geometry=previous["mutually_unique_alarm_pairs"])
    result = {}
    for name, pairs in (("unique_refs", grounded), ("geometry", geometries)):
        if len(pairs) != expected[name]:
            raise ValueError("Rebuilt pair count differs from previous published forensics")
        positions = np.asarray(pairs, dtype=int)
        result[name] = {day: keys[positions[:, column]]
                        for column, (day, keys) in enumerate(zip(recurrence.DATES, picked, strict=True))}
    return result


def original_same_recall_cut(frames):
    scores = sorted((s for frame in frames.values()
                     for s in frame.candidates[frame.roles == "tp", 0]), reverse=True)
    cutoff = scores[TARGET_SHIPS - 1]
    if sum(score >= cutoff for score in scores) != TARGET_SHIPS:
        raise ValueError("Full score-tie group cannot reach exactly the target number of ships")
    return float(cutoff)


def report_counts(roles):
    counts = Counter(roles)
    extra = sum(counts[kind] for kind in EXTRA_ROLES)
    return dict(roles=dict(counts), ships=counts["tp"], extra=extra,
                extra_per_1000_km2=extra * 1000 / AREA_KM2,
                over_budget=max(extra - AREA_BUDGET, 0),
                confirmed_nonship=counts["explicit_nonship"])


def rescore(frames, skip, cutoff):
    from score_ground import mark_scene

    pooled, dates = [], {}
    for date, frame in frames.items():
        removed = np.zeros(len(frame.roles), dtype=bool)
        removed[skip[date]] = True
        if np.any(removed & (frame.roles != "explicit_nonship")):
            raise ValueError("Listed removal contains a role other than explicit nonship")
        take = (frame.candidates[:, 0] >= cutoff) & ~removed
        scores = frame.candidates[take, 0]
        rows, merged = mark_scene(frame.refs, [(score, point, 0) for score, point in
                                              zip(scores, inverse_utm(frame.locations[take]), strict=True)])
        if merged or not np.array_equal(rows, list(zip(scores, frame.roles[take], strict=True))):
            raise ValueError("Retained roles or score order changed under exact deletion")
        roles = [role for _, role in rows]
        # Area density is pooled over the two independently searched dates.
        dates[date] = dict(Counter(roles))
        pooled.extend(roles)
    return dict(**report_counts(pooled), by_date_roles=dates)


def run(data, project):
    frames, locks = original_inputs(data, project)
    deletions = {"original": {d: np.empty(0, dtype=int) for d in frames}, **paired_nonship_rows(frames)}
    cutoffs = dict(july_frozen=float(locks["cal_recall80"]), same_132_development=original_same_recall_cut(frames))
    measured = {}
    for name, cut in cutoffs.items():
        outputs = {arm: rescore(frames, removed, cut) for arm, removed in deletions.items()}
        original = outputs["original"]
        for branch in outputs.values():
            if branch["ships"] != original["ships"]:
                raise ValueError("An exact explicit nonship removal cannot change retained ship matches")
            branch["extra_removed"] = original["extra"] - branch["extra"]
        measured[name] = dict(threshold=cut, arms=outputs)

    if (measured["july_frozen"]["arms"]["original"]["ships"],
        measured["july_frozen"]["arms"]["original"]["extra"],
        measured["same_132_development"]["arms"]["original"]["ships"],
        measured["same_132_development"]["arms"]["original"]["extra"]) != (136, 631, 132, 370):
        raise ValueError("Fixed or matched-recall baseline differs from previously released results")

    return dict(area_km2=AREA_KM2, reference_ship_events=165, extra_budget=AREA_BUDGET,
                counts_at_operating_points=measured,
                selection=dict(anchor_radius_m=50, matched_pair_rows_per_date={
                    arm: {day: len(rows) for day, rows in sets.items()}
                    for arm, sets in deletions.items() if arm != "original"}),
                retrospective_known_labels_and_both_dates=True, formal_confirmation_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    payload = recurrence.serialize(run(args.data, args.project))
    out = HERE / "results.json"
    if args.verify:
        if payload != out.read_bytes():
            raise ValueError("Recomputed aggregates differ from saved results")
        hashes = {p: sha256((HERE / p).read_bytes()).hexdigest()
                  for p in ("removal.py", "PROTOCOL_ZH.md", "results.json")}
        (HERE / "verification.json").write_bytes(recurrence.serialize(dict(byte_exact=True, sha256=hashes)))
    else:
        out.write_bytes(payload)
    print(sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
