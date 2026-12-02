"""Retrospective original-RD threshold envelope by a fixed July background split."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_soft_focus_ranking"))
from frontier import EXPLICIT, IGNORED, SHIP, UNMATCHED, assign_count, optimize

DAYS = ("20200824", "20200910")
FAMILIES = (
    "rd_common",
    "rd_per_day",
    "support_common",
    "support_per_day",
    "context_common",
    "context_per_day",
    "beam_support_common",
    "beam_context_common",
)


@dataclass
class ContextBank:
    scores: np.ndarray
    scenes: np.ndarray
    contrast: np.ndarray
    supported: np.ndarray
    beams: np.ndarray
    compact: np.ndarray
    kind: np.ndarray
    eligible: list
    ships: int
    area: float


def load(data, project):
    sys.path.insert(0, str(PUBLIC / "echo_native_confirmation"))
    import confirm_native as native

    scorer, _, route, _ = native.prepare(data, project)
    from score_ground import xyz

    collected = defaultdict(list)
    ships, area = 0, 0.0
    for scene, day in enumerate(DAYS):
        _, (full, refs, measured_area, affine, inverse) = next(native.mask_banks(day, data))
        with np.load(data / HERE.name / f"{day}_rows.npz", allow_pickle=False) as rows:
            calls = rows["calls"]
            support = rows["fit_avail"].astype(bool)
            contrast = rows["features"][:, 0]
            beams = rows["beams"]
            compact = rows["tight"].astype(bool)
        assert calls.shape == (len(compact), 3)
        assert len(compact) == len(contrast) == len(support)
        assert beams.shape == compact.shape and (beams[support] >= 0).all()
        assert np.isfinite(calls).all() and np.isfinite(contrast[support]).all()
        np.testing.assert_array_equal(compact, calls[:, 0] >= route["compact"])
        assert np.all(np.diff(calls[:, 0]) <= 0)
        assert set(map(tuple, calls)).issubset(set(map(tuple, full)))
        fixed = Counter(role for _, role in scorer.mark(calls[compact], refs, affine, inverse))
        expected = (
            {"tp": 39, "explicit_nonship": 93, "unmatched": 23, "duplicate": 1, "ignored": 11},
            {"tp": 98, "explicit_nonship": 110, "unmatched": 188, "ignored": 10},
        )[scene]
        assert fixed == expected, (day, fixed)
        labels = [role for role, _ in refs]
        ship_ids = {row: ships + offset for offset, row in enumerate(
            row for row, role in enumerate(labels) if role == "ship")}
        longitude, latitude = inverse.transform(*(affine * (calls[:, 2] + .5, calls[:, 1] + .5)))
        tree = cKDTree([point for _, point in refs])
        for nearby in tree.query_ball_point(xyz(latitude, longitude).T, 200.0):
            possible = [ship_ids[row] for row in nearby if row in ship_ids]
            collected["eligible"].append(possible)
            if possible:
                kind = SHIP
            elif any(labels[row] == "uncertain" for row in nearby):
                kind = IGNORED
            else:
                kind = EXPLICIT if nearby else UNMATCHED
            collected["kind"].append(kind)
        collected["scores"].extend(calls[:, 0])
        collected["contrast"].extend(contrast)
        collected["supported"].extend(support)
        collected["beams"].extend(beams)
        collected["compact"].extend(compact)
        collected["scenes"].extend(np.full(len(calls), scene, dtype=int))
        ships += len(ship_ids)
        area += measured_area
    for field in ("scores", "scenes", "contrast", "supported", "beams", "compact", "kind"):
        collected[field] = np.asarray(collected[field])
    assert len(collected["scores"]) == 713 and collected["compact"].sum() == 573
    assert ships == 169 and abs(area - 3418.952) < .001
    return ContextBank(**collected, ships=ships, area=area)


def strata(bank, split, name):
    if name.startswith("rd_"):
        base = np.zeros(len(bank.scores), dtype=int)
        count = 1
    elif name in ("support_common", "support_per_day", "beam_support_common"):
        base = bank.supported.astype(int)
        count = 2
    else:
        base = np.where(bank.supported, 1 + (bank.contrast >= split), 0)
        count = 3
    if name.startswith("beam_"):
        _, beam_group = np.unique(bank.beams, return_inverse=True)
        return base + count * beam_group
    return base + count * bank.scenes if name.endswith("per_day") else base


def summarize_strata(bank, split, admitted):
    groups = strata(bank, split, "context_common")
    return {
        day: {label: int((admitted & (bank.scenes == scene) & (groups == group)).sum())
              for group, label in enumerate(("missing_support", "below_july_median", "at_or_above_july_median"))}
        for scene, day in enumerate(DAYS)
    }


def run(data, project, calibration, output):
    with calibration.open(encoding="utf-8") as stream:
        split = float(json.load(stream)["feature0_july_median_db"])
    assert np.isfinite(split)
    bank = load(data, project)
    budget = int(bank.area // 1000)
    target = int(np.ceil(.8 * bank.ships))
    result = {
        "reference_ships": bank.ships,
        "area_km2": bank.area,
        "reference_recall_target_ships": target,
        "area_budget": budget,
        "formal_confirmation_scored": False,
        "feature0_july_median_db": split,
        "inference": "exact retrospective original RD prefix bounds under best 200m one-to-one matching",
        "grouping": {
            "rd": "no background information",
            "support": "usable outer annulus measurement or missing coverage",
            "context": "below or at/above the fixed July median among usable measurements, with missing coverage separate",
            "beam": "original native sub-swath, with absent native support in its own group",
            "per_day": "separate thresholds for each late acquisition",
        },
        "scope": {},
    }
    for name, admitted in (("compact", bank.compact), ("wide", np.ones(len(bank.scores), dtype=bool))):
        data_row = {
            "candidate_count": int(admitted.sum()),
            "maximum_matching_over_entire_route": assign_count(bank.eligible, np.flatnonzero(admitted), bank.ships),
            "calibrated_split_support": summarize_strata(bank, split, admitted),
            "families": {},
        }
        for family in FAMILIES:
            groups = strata(bank, split, family)
            modes = {"active_threshold_groups": len(np.unique(groups[admitted]))}
            for mode, free in (("reference_extra", False), ("all_unmatched_free", True)):
                best = optimize(bank, admitted, groups, budget, None, free)
                required = optimize(bank, admitted, groups, budget, target, free)
                modes[mode] = {
                    "attainable_within_area_budget": best,
                    "minimum_charge_at_recall_target": required,
                }
            data_row["families"][family] = modes
            print(name, family, modes["reference_extra"]["attainable_within_area_budget"]["ships"],
                  modes["reference_extra"]["minimum_charge_at_recall_target"]["charged_extra"], flush=True)
        original = data_row["families"]["rd_common"]["reference_extra"]
        assert original["attainable_within_area_budget"]["ships"] == 5
        assert original["minimum_charge_at_recall_target"]["charged_extra"] == 349
        result["scope"][name] = data_row
    output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--calibration", type=Path, default=HERE / "calibration.json")
    parser.add_argument("--output", type=Path, default=HERE / "context_frontier.json")
    args = parser.parse_args()
    run(args.data, args.project, args.calibration, args.output)
