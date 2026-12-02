"""Exact retrospective envelope for original-RD rank within fixed focus-distance bands."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DAYS = ("20200824", "20200910")
SHIP, EXPLICIT, UNMATCHED, IGNORED = range(4)
GROUPING = ("rd_common", "focus_presence_common", "focus_distance_common", "focus_distance_per_day")


@dataclass
class Bank:
    scores: np.ndarray
    scenes: np.ndarray
    distance: np.ndarray
    available: np.ndarray
    compact: np.ndarray
    kind: np.ndarray
    eligible: list
    ships: int
    area: float


def load(data, project):
    public = HERE.parent
    sys.path.insert(0, str(public / "echo_native_confirmation"))
    import confirm_native as native

    scorer, _, route, _ = native.prepare(data, project)
    from score_ground import xyz

    collected = defaultdict(list)
    ships, area = 0, 0.0
    for scene, day in enumerate(DAYS):
        _, (full, refs, measured_area, affine, inverse) = next(native.mask_banks(day, data))
        with np.load(data / HERE.name / f"{day}_rows.npz", allow_pickle=False) as rows:
            calls = rows["calls"]
            available = rows["avail"].astype(bool)
            distance = rows["matched_features"][:, 0]
            compact = rows["tight"].astype(bool)
        assert calls.shape[1] == 3 and len(calls) == len(distance) == len(available) == len(compact)
        assert np.isfinite(calls).all() and np.isfinite(distance[available]).all()
        np.testing.assert_array_equal(compact, calls[:, 0] >= route["compact"])
        assert np.all(np.diff(calls[:, 0]) <= 0)
        assert set(map(tuple, calls)).issubset(set(map(tuple, full)))
        fixed = Counter(k for _, k in scorer.mark(calls[compact], refs, affine, inverse))
        expected = ({"tp": 39, "explicit_nonship": 93, "unmatched": 23, "duplicate": 1, "ignored": 11},
                    {"tp": 98, "explicit_nonship": 110, "unmatched": 188, "ignored": 10})[scene]
        assert fixed == expected, (day, fixed)
        roles = [role for role, _ in refs]
        ship_ids = {i: ships + j for j, i in enumerate(i for i, role in enumerate(roles) if role == "ship")}
        long, lat = inverse.transform(*(affine * (calls[:, 2] + .5, calls[:, 1] + .5)))
        tree = cKDTree([p for _, p in refs])
        for indices in tree.query_ball_point(xyz(lat, long).T, 200.):
            eligible = [ship_ids[i] for i in indices if i in ship_ids]
            collected["eligible"].append(eligible)
            kind = SHIP if eligible else IGNORED if any(roles[i] == "uncertain" for i in indices) \
                else EXPLICIT if indices else UNMATCHED
            collected["kind"].append(kind)
        collected["scores"].extend(calls[:, 0])
        collected["distance"].extend(distance)
        collected["available"].extend(available)
        collected["compact"].extend(compact)
        collected["scenes"].extend(np.full(len(calls), scene, dtype=int))
        ships += len(ship_ids)
        area += measured_area
    for field in ("scores", "scenes", "distance", "available", "compact", "kind"):
        collected[field] = np.asarray(collected[field])
    assert ships == 169 and abs(area - 3418.952) < .001
    return Bank(**collected, ships=ships, area=area)


def strata(bank, name):
    if name == "rd_common":
        return np.zeros(len(bank.scores), dtype=int)
    if name == "focus_presence_common":
        return np.where(bank.available, (bank.distance > 200.).astype(int), 2)
    bands = np.where(bank.available, np.searchsorted([100., 200.], bank.distance, side="left"), 3)
    return bands + 4 * bank.scenes if name == "focus_distance_per_day" else bands


def assign_count(edges, selected, ships):
    pairs = [(i, ship) for i in selected for ship in edges[i]]
    if not pairs:
        return 0
    left, right = zip(*pairs, strict=True)
    graph = csr_matrix((np.ones(len(left), dtype=np.int8), (left, right)), shape=(len(edges), ships))
    return int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())


def optimize(bank, admitted, groups, budget, target, unmatched_free):
    """Forecast attainable labels with globally optimal matching and retrospective thresholds."""
    picked = np.flatnonzero(admitted)
    if not len(picked):
        raise ValueError("Missing candidate rows for retrospective envelope")
    blocks = {}
    chronology = defaultdict(list)
    for i in picked:
        key = int(groups[i]), float(bank.scores[i])
        if key not in blocks:
            blocks[key] = len(blocks)
            chronology[key[0]].append((key[1], blocks[key]))
    mandatory = []
    for items in chronology.values():
        ordered = sorted(items, reverse=True)
        mandatory.extend({lower: 1, higher: -1} for (_, higher), (_, lower) in zip(ordered, ordered[1:]))
    node_count = len(blocks)
    refs = defaultdict(dict)
    edges = 0
    for i in picked:
        if not bank.eligible[i]:
            continue
        column = blocks[int(groups[i]), float(bank.scores[i])]
        supply = {column: -1}
        for s in bank.eligible[i]:
            signal = node_count + edges
            supply[signal] = 1
            refs[s][signal] = 1
            edges += 1
        mandatory.append(supply)
    comparison_upper = len(mandatory)
    mandatory.extend(refs.values())
    n = node_count + edges
    gains = np.r_[np.zeros(node_count), np.ones(edges)]
    expense = -gains.copy()
    paid_kinds = {SHIP, EXPLICIT} if unmatched_free else {SHIP, EXPLICIT, UNMATCHED}
    for i in picked:
        expense[blocks[int(groups[i]), float(bank.scores[i])]] += bank.kind[i] in paid_kinds
    limits_lower = np.r_[np.full(len(mandatory), -np.inf), -np.inf, -np.inf]
    # Prefix and candidate limits are <=0. Each independent reference is used at most once.
    limits_upper = np.r_[np.zeros(comparison_upper), np.ones(len(refs)), budget, np.inf]
    row_ids, col_ids, entries = [], [], []
    for row, rule in enumerate(mandatory):
        for col, value in rule.items():
            row_ids.append(row)
            col_ids.append(col)
            entries.append(value)
    geometry = coo_matrix((entries, (row_ids, col_ids)), shape=(len(mandatory), n)).tocsr()
    constraints = vstack((geometry, csr_matrix(expense[None]), csr_matrix(gains[None])), format="csr")
    limits_lower[-1] = target if target is not None else -np.inf
    if target is not None:
        limits_upper[-2] = np.inf
    # Lexicographic tie break maximizes hits first and then minimizes charged alarms.
    objective = expense if target is not None else expense - (len(picked) + 1) * gains
    solution = milp(objective, integrality=np.ones(n), bounds=Bounds(0., 1.),
                    constraints=LinearConstraint(constraints, limits_lower, limits_upper),
                    options={"mip_rel_gap": 0., "time_limit": 45.})
    if solution.status == 2:
        assert target is not None
        return None
    if not solution.success or getattr(solution, "mip_gap", 0.) > 1e-8:
        raise RuntimeError(f"Envelope solver status {solution.status}: {solution.message}")
    witness = np.rint(solution.x)
    assert np.max(np.abs(solution.x - witness)) < 1e-5
    chosen = [i for i in picked if witness[blocks[int(groups[i]), float(bank.scores[i])]]]
    verification = constraints @ witness
    assert np.all(verification >= limits_lower) and np.all(verification <= limits_upper)
    hits = assign_count(bank.eligible, chosen, bank.ships)
    classes = Counter(bank.kind[chosen])
    duplicate = classes[SHIP] - hits
    charged = classes[EXPLICIT] + (0 if unmatched_free else classes[UNMATCHED]) + duplicate
    assert hits >= int(gains @ witness) and charged <= int(expense @ witness)
    # An independent sparse matching can only attain the same optimum or a lower-cost tie.
    assert (target is not None or hits == int(gains @ witness)) and charged == int(expense @ witness)
    return {"ships": hits, "charged_extra": charged, "explicit_nonship": classes[EXPLICIT],
            "unmatched": classes[UNMATCHED], "duplicate": duplicate, "ignored": classes[IGNORED]}


def run(data, project, output):
    bank = load(data, project)
    budget = int(bank.area // 1000)
    target = int(np.ceil(.8 * bank.ships))
    result = {"reference_ships": bank.ships, "area_km2": bank.area, "reference_recall_target_ships": target,
              "area_budget": budget, "formal_confirmation_scored": False,
              "inference": "exact retrospective threshold envelope under optimal one-to-one 200m matching",
              "scope": {}}
    for scope, admitted in (("compact", bank.compact), ("wide", np.ones(len(bank.scores), dtype=bool))):
        data_row = {"candidate_count": int(admitted.sum()),
                    "maximum_matching_over_entire_route": assign_count(bank.eligible, np.flatnonzero(admitted), bank.ships),
                    "families": {}}
        for name in GROUPING:
            groups = strata(bank, name)
            evaluation = {}
            for mode, free in (("reference_extra", False), ("all_unmatched_free", True)):
                best = optimize(bank, admitted, groups, budget, None, free)
                required = optimize(bank, admitted, groups, budget, target, free)
                evaluation[mode] = {"attainable_within_area_budget": best, "minimum_charge_at_recall_target": required}
            data_row["families"][name] = evaluation
            print(scope, name, *(evaluation[k]["attainable_within_area_budget"]["ships"] for k in evaluation),
                  flush=True)
        result["scope"][scope] = data_row
    output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "frontier.json")
    arguments = parser.parse_args()
    run(arguments.data, arguments.project, arguments.output)
