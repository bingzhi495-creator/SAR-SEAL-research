"""Estimate geographic and temporal transfer of fixed RD score thresholds."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("ordinary", "global_tail", "local_tail", "displaced_tail", "hard_tail")
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
CHARGE = ("explicit_nonship", "unmatched", "duplicate")
FOLDS = 4
EARLY_CELLS = dict(zip(DAYS, (833033, 2243659), strict=True))
LATE_SCOPES = {"full": (165, 3207.8956), "sub": (32, 410.9172)}
MODES = ("pooled_recall80", "date_balanced_recall80", "pooled_nonship90", "date_balanced_nonship90")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def fold(day, block):
    tag = f"west-calibration-by-spatial-block/{day}/{block[0]}/{block[1]}".encode()
    return int.from_bytes(sha256(tag).digest()[:4], "big") % FOLDS


def area_by_fold(data, day, reference):
    path = data / "dense_polar_channels" / day
    areas = np.zeros(FOLDS, dtype=np.int64)
    names = load(reference.ordinary(path / "grid.json"))["files"]
    if len(names) != len(set(names)):
        raise ValueError("Repeated measurement tile")
    block, guard = reference.BLOCK, reference.GUARD
    for name in names:
        row, col = map(int, Path(name).stem.split("_"))
        if name != f"{row}_{col}.npz":
            raise ValueError("Unexpected calibration tile name")
        ij = row // block, col // block
        assignment = sha256(f"{day}/{ij[0]}/{ij[1]}".encode()).digest()[:4]
        if int.from_bytes(assignment, "big") % 3:
            continue
        with np.load(reference.ordinary(path / name), allow_pickle=False) as tile:
            sr, sc, h, w = tile["core"]
            a, b = tile["offset"]
            if (a + sr, b + sc) != (row, col):
                raise ValueError("Original tile core has different origin")
            ys, xs = np.ogrid[row:row + h, col:col + w]
            yr, xr = ys % block, xs % block
            valid = (yr >= guard) & (yr < block - guard) & (xr >= guard) & (xr < block - guard)
            areas[fold(day, ij)] += np.count_nonzero(tile["domain"][sr:sr + h, sc:sc + w] & valid)
    if areas.sum() != EARLY_CELLS[day]:
        raise ValueError("Original calibration area did not reproduce")
    return areas


def early_geometry(day, frames, engine, reference, project, data):
    orig = frames["ordinary"]
    truth, grid = engine.references(project, data, day)
    space = engine.sphere(orig, grid)
    scene, tree = engine.scene(orig, space, truth)
    coords = np.asarray([point for _, point in truth])
    lon = np.rad2deg(np.arctan2(coords[:, 1], coords[:, 0]))
    lat = np.rad2deg(np.arctan2(coords[:, 2], np.hypot(coords[:, 0], coords[:, 1])))
    col_row = np.floor((reference.utm(lon, lat, grid.zone) - grid.origin) / [20., -20.]).astype(int)
    reference_block = col_row[:, ::-1] // reference.BLOCK
    candidate_block = orig[:, 1:].astype(int) // reference.BLOCK
    for own, neighbors in zip(candidate_block, tree.query_ball_point(space, 200.), strict=True):
        if any(np.any(reference_block[i] != own) for i in neighbors):
            raise ValueError("An association crosses the pre-existing spatial guard")
    fold_ids = np.array([fold(day, block) for block in candidate_block])
    shipfolds = Counter(fold(day, reference_block[i]) for i in scene.ship_ids)
    return scene, fold_ids, shipfolds, candidate_block


def marked(scene, frames):
    return {name: scene.mark(frames[name]) for name in ARMS}


def recall_cut(positive_scores, references):
    required = (4 * references + 4) // 5
    if not references or len(positive_scores) < required:
        return None
    return float(np.sort(positive_scores)[-required])


def negative_cut(negative_scores):
    if not len(negative_scores):
        return None
    allowed = len(negative_scores) // 10
    # The candidate at this boundary and every identical score must be excluded.
    return float(np.nextafter(np.sort(negative_scores)[-allowed - 1], np.inf))


def calibration_thresholds(source, known_ships):
    positive = {day: np.array([x[0] for x in rows if x[1] == "tp"]) for day, rows in source.items()}
    negative = {day: np.array([x[0] for x in rows if x[1] == "explicit_nonship"]) for day, rows in source.items()}
    recall_by_date = [recall_cut(positive[day], n) for day, n in known_ships.items()]
    negative_by_date = [negative_cut(negative[day]) for day in known_ships]
    return {
        "pooled_recall80": recall_cut(np.concatenate(list(positive.values())), sum(known_ships.values())),
        "date_balanced_recall80": None if any(x is None for x in recall_by_date) else min(recall_by_date),
        "pooled_nonship90": negative_cut(np.concatenate(list(negative.values()))),
        "date_balanced_nonship90": None if any(x is None for x in negative_by_date) else max(negative_by_date),
    }


def score_at(rows, ships, cut):
    if cut is None:
        return None
    counted = Counter(row[1] for row in rows if row[0] >= cut)
    roles = {name: counted[name] for name in ROLES}
    labeled_nonship = sum(row[1] == "explicit_nonship" for row in rows)
    extras = sum(roles[name] for name in CHARGE)
    return {
        "known_ship_references": ships, "confirmed_nonship_candidate_denominator": labeled_nonship,
        "roles": roles, "charged": extras,
        "precision": (roles["tp"] / (roles["tp"] + extras)) if roles["tp"] + extras else None,
        "recall": roles["tp"] / ships if ships else None,
    }


def evaluate_all(by_day, known_ships, cut):
    if cut is None:
        return None
    return {
        "by_day": {d: score_at(rows, known_ships[d], cut) for d, rows in by_day.items()},
        "pooled": score_at([row for rows in by_day.values() for row in rows], sum(known_ships.values()), cut),
    }


def collect_report(early, areas, predecessors):
    deployments, results = {}, {}
    known = {day: sum(early[day][2].values()) for day in DAYS}
    for arm in ARMS:
        original = {day: early[day][0][arm] for day in DAYS}
        schemes = calibration_thresholds(original, known)
        schemes.update({"published_high": predecessors[arm]["cal_recall80"],
                        "published_strict": predecessors[arm]["cal_strict"]})
        deployments[arm] = schemes
        folds, sums = {}, {}
        for hold in range(FOLDS):
            fit, test, n_fit, n_test, independent_blocks = {}, {}, {}, {}, {}
            for day in DAYS:
                _, fm, rfold, parents = early[day]
                fit[day] = [m for m in original[day] if fm[m[3]] != hold]
                test[day] = [m for m in original[day] if fm[m[3]] == hold]
                n_test[day] = rfold[hold]
                n_fit[day] = known[day] - rfold[hold]
                independent_blocks[day] = {
                    "counts_in_fit": len({tuple(parents[m[3]]) for m in fit[day] if m[1] == "explicit_nonship"}),
                    "counts_in_test": len({tuple(parents[m[3]]) for m in test[day] if m[1] == "explicit_nonship"}),
                }
            estimates = calibration_thresholds(fit, n_fit)
            folds[hold] = {
                "cutoffs": estimates,
                "known_nonship_blocks": independent_blocks,
                "held_observed_search_cells": {day: int(areas[day][hold]) for day in DAYS},
                "held": {name: evaluate_all(test, n_test, cut) for name, cut in estimates.items()},
                "fit": {name: evaluate_all(fit, n_fit, cut) for name, cut in estimates.items()},
            }
        for rule in MODES:
            for day in DAYS:
                outcomes = [record["held"][rule]["by_day"][day] for record in folds.values()
                            if record["held"][rule] is not None]
                counts = Counter()
                for outcome in outcomes:
                    counts.update(outcome["roles"])
                sums.setdefault(rule, {})[day] = {
                    "available_folds": len(outcomes),
                    "available_known_ships": sum(x["known_ship_references"] for x in outcomes),
                    "available_confirmed_nonship_candidates": sum(x["confirmed_nonship_candidate_denominator"]
                                                                  for x in outcomes),
                    "roles": {role: counts[role] for role in ROLES},
                }
        results[arm] = {
            "full_july": {rule: evaluate_all(original, known, cut) for rule, cut in schemes.items()},
            "folds": folds, "out_of_fold_pooled_by_date": sums,
        }
    return deployments, results


def self_check():
    assert recall_cut([4., 3., 3., 1.], 5) == 1.
    assert recall_cut([5., 4.], 4) is None
    assert negative_cut([7., 7., 6.] + [0.] * 7) > 7.
    assert negative_cut([2.] * 9 + [3.]) < 3.
    assert all(0 <= fold("20200719", (i, i + 1)) < FOLDS for i in range(10))
    assert negative_cut([]) is None


def run(project, data, output):
    self_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / d) for d in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    reference = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_seed_consensus/early_reference.py")))
    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py"))).engine
    archive = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_budget_recovery/replay.py")))
    original_source = load(PUBLIC / "west_annotation_priority/lock.json")["candidate_sha256"]
    score_sources = {}

    def ordinary_scores(day, scope):
        by_arm = archive.banks(data, day, scope)
        compared = by_arm["ordinary"]
        candidate_sha = sha256(np.asarray(compared, dtype="<f8").tobytes()).hexdigest()
        key = f"{day}/{scope}"
        if original_source[key] != candidate_sha:
            raise ValueError("Archive did not reproduce the original candidate positions and values")
        scores = {}
        for arm in ARMS:
            aligned = archive.align(compared, by_arm[arm])
            if not np.isfinite(aligned).all():
                raise ValueError("A compared score is missing")
            # Preserve the published within-score order of each frozen rank.
            scores[arm] = by_arm[arm]
        score_sources[key] = {arm: sha256(np.asarray(score, dtype="<f8").tobytes()).hexdigest()
                              for arm, score in scores.items()}
        return scores

    area = {day: area_by_fold(data, day, reference) for day in DAYS}
    thresholds = archive.read_parameters(data)[0]
    early = {}
    for day in DAYS:
        values = ordinary_scores(day, "full")
        scene, foldids, rfold, blocks = early_geometry(day, values, engine, reference, project, data)
        early[day] = marked(scene, values), foldids, rfold, blocks
    methods, validation = collect_report(early, area, thresholds)
    baseline = validation["ordinary"]["full_july"]["published_high"]["pooled"]
    if (baseline["known_ship_references"], baseline["roles"]["tp"], baseline["charged"]) != (88, 71, 316):
        raise ValueError("Archived early marks changed")
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "fixed_early_candidate_scores_sha256": score_sources,
        "full_july_deployment_cutoffs": methods,
        "fold_cutoffs": {arm: {k: cell["cutoffs"] for k, cell in r["folds"].items()} for arm, r in validation.items()},
        "late_reference_read_before_lock": False, "formal_confirmation_scored": False,
    })
    late = {}
    for scope, (denominator, km2) in LATE_SCOPES.items():
        marks, counts = {}, {}
        for day in LATE:
            frame = ordinary_scores(day, scope)
            full = frame["ordinary"] if scope == "full" else engine.original(data, day, "full")
            origin = engine.audit.origin(data, day, full)
            truth = engine.audit.references(project, data, day, origin)[scope]
            scene = engine.scene_for(frame["ordinary"], truth, origin)
            marks[day], counts[day] = marked(scene, frame), len(scene.ship_ids)
        if sum(counts.values()) != denominator:
            raise ValueError("Late geographic reference denominator changed")
        late[scope] = {
            "observed_area_km2": km2, "area_budget": int(km2 // 1000),
            "outcomes": {arm: {rule: evaluate_all({day: marks[day][arm] for day in LATE}, counts, cut)
                               for rule, cut in cuts.items()} for arm, cuts in methods.items()},
        }
        base = late[scope]["outcomes"]["ordinary"]["published_high"]["pooled"]
        expected = (136, 631) if scope == "full" else (27, 59)
        if (base["roles"]["tp"], base["charged"]) != expected:
            raise ValueError("Original high late workpoint did not reproduce")
        print(scope, {arm: {k: ((v["pooled"]["roles"]["tp"], v["pooled"]["charged"],
                                   v["pooled"]["roles"]["explicit_nonship"]) if v is not None else None)
                            for k, v in out.items()} for arm, out in late[scope]["outcomes"].items()}, flush=True)
    write(output / "results.json", {
        "actual_candidate_score_digests": score_sources, "actual_held_cells": {day: v.tolist() for day, v in area.items()},
        "july_calibration": validation, "late_geographic_transfer": late, "formal_confirmation_scored": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="spatial_block_verification_", dir=HERE) as temp:
            replay = Path(temp)
            run(args.project, args.data, replay)
            names = ("lock.json", "results.json")
            if any((replay / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent rerun changed staged bytes")
        write(HERE / "verification.json", {"byte_identical_independent_replay": True, "synthetic_controls_passed": True,
                                           "sha256": {n: digest(HERE / n) for n in (*names, "study.py")}})
    else:
        run(args.project, args.data, HERE)


if __name__ == "__main__":
    main()
