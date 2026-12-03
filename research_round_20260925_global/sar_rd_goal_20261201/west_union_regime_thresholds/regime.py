"""Strict pooled and per-support cutoffs on the same two native RD input regimes."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
REGIMES = ("cfar_available", "short_only")
BUDGETS = ("known", "known_and_unmatched")
EXTRA = ("explicit_nonship", "unmatched", "duplicate")


@dataclass
class Frame:
    graph: object
    rows: np.ndarray
    regime: np.ndarray

    def __post_init__(self):
        associations = [self.graph.neighbors[self.graph.order[tuple(row[1:])]] for row in self.rows]
        self.known = np.asarray([not refs and kind == "explicit_nonship" for refs, kind in associations])
        self.unknown = np.asarray([not refs and kind == "unmatched" for refs, kind in associations])
        self.edge_rows = np.asarray([j for j, (refs, _) in enumerate(associations) for _ in refs], dtype=int)
        self.edge_cols = np.asarray([ref for refs, _ in associations for ref in refs], dtype=int)
        self.ship_neighbor = np.zeros(len(self.rows), dtype=bool)
        self.ship_neighbor[self.edge_rows] = True

    def select(self, thresholds):
        accepted = np.zeros(len(self.rows), dtype=bool)
        for j, cut in enumerate(thresholds):
            if cut is not None:
                accepted |= (self.regime == j) & (self.rows[:, 0] >= cut)
        return accepted

    def capacity(self, thresholds):
        use = self.select(thresholds)[self.edge_rows]
        if not use.any():
            return 0
        # The active candidate vertices suffice and keep repeated oracle solves small.
        _, active_rows = np.unique(self.edge_rows[use], return_inverse=True)
        shape = (int(active_rows.max()) + 1, len(self.graph.events))
        graph = csr_matrix((np.ones(int(use.sum()), dtype=np.uint8),
                            (active_rows, self.edge_cols[use])), shape=shape)
        return int(np.sum(maximum_bipartite_matching(graph, perm_type="column") >= 0))


@dataclass
class Inventory:
    thresholds: tuple
    costs: np.ndarray
    changes_edge: np.ndarray

    def furthest(self, budget):
        ix = np.searchsorted(self.costs, budget, side="right") - 1
        return self.thresholds[ix]


def make_inventory(score, penalty, ship_neighbor):
    if not len(score):
        return Inventory((None,), np.array([0]), np.array([True]))
    order = np.argsort(-score, kind="stable")
    values = score[order]
    ends = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    costs = np.r_[0, np.cumsum(penalty[order])[ends]]
    grows = np.r_[True, np.diff(np.r_[0, np.cumsum(ship_neighbor[order])[ends]]) > 0]
    return Inventory((None, *map(float, values[ends])), costs, grows)


def inventory(frames, regime, cost_type):
    score, penalty, ships = [], [], []
    for f in frames.values():
        at = f.regime == regime
        score.append(f.rows[at, 0])
        fixed = f.known | f.unknown if cost_type == "known_and_unmatched" else f.known
        penalty.append(fixed[at])
        ships.append(f.ship_neighbor[at])
    return make_inventory(np.concatenate(score), np.concatenate(penalty), np.concatenate(ships))


def div(a, b):
    return a / b if b else None


def observed(frames, thresholds, n, area):
    all_counts = Counter()
    by_day, by_regime = {}, {}
    for day, f in frames.items():
        records = f.graph.mark(f.rows[f.select(thresholds)])
        counts = Counter(row[1] for row in records)
        by_day[day] = dict(counts)
        all_counts.update(counts)
        groups = {name: Counter() for name in REGIMES}
        row_index = np.full(len(f.graph.order), -1, dtype=int)
        for i, coords in enumerate(f.rows[:, 1:]):
            row_index[f.graph.order[tuple(coords)]] = i
        for _, role, _, idx in records:
            row = row_index[idx]
            assert row >= 0
            groups[REGIMES[f.regime[row]]][role] += 1
        by_regime[day] = {key: dict(values) for key, values in groups.items()}
    tp = all_counts["tp"]
    fp = sum(all_counts[x] for x in EXTRA)
    return dict(tp=tp, fp=fp, recall=div(tp, n), precision=div(tp, tp + fp),
                accepted=bool(5 * tp >= 4 * n and tp >= 9 * fp and 1000 * fp <= area),
                fixed_lower_cost=all_counts["explicit_nonship"] + all_counts["unmatched"],
                by_day=by_day, by_day_regime=by_regime, breakdown=dict(all_counts))


def select_calibration(frames, ships, area):
    budget = int(area // 1000)
    a, b = (inventory(frames, k, "known_and_unmatched") for k in range(2))
    best, examined = ((0, 0, 0, 0, 0), (None, None), observed(frames, (None, None), ships, area)), 0
    for j in range(int(np.searchsorted(a.costs, budget, side="right"))):
        for k in range(int(np.searchsorted(b.costs, budget - a.costs[j], side="right"))):
            thresholds = (a.thresholds[j], b.thresholds[k])
            rec = observed(frames, thresholds, ships, area)
            examined += 1
            assert a.costs[j] + b.costs[k] == rec["fixed_lower_cost"]
            if rec["fp"] > budget or not rec["tp"] or rec["tp"] < 9 * rec["fp"]:
                continue
            total_rows = sum(rec["breakdown"].values())
            key = (rec["tp"], -rec["fp"], -total_rows, -j, -k)
            if key > best[0]:
                best = (key, thresholds, rec)
    return dict(thresholds=best[1], selected=best[2], exact_enumerated_pairs=examined,
                budget=budget, ready_prefixes=[len(a.thresholds), len(b.thresholds)])


def optimistic(frames, costs, budget, target):
    a, b = (inventory(frames, j, costs) for j in range(2))
    # Prefixes with equal cost can be replaced by the largest such prefix. Prefixes
    # that add no eligible edge cannot improve the objective at the same/larger cost.
    spends = np.unique(a.costs[a.changes_edge])
    cached = {}

    def bound(n):
        out = (-1, None, None)
        for spent in spends[spends <= n]:
            cuts = (a.furthest(spent), b.furthest(n - spent))
            if cuts not in cached:
                cached[cuts] = sum(f.capacity(cuts) for f in frames.values())
            if cached[cuts] > out[0]:
                out = (cached[cuts], cuts, [int(spent), int(n - spent)])
        return out

    hit, cuts, split = bound(budget)
    highest_cost = int(a.costs[-1] + b.costs[-1])
    top_hit = sum(f.capacity(tuple(x.thresholds[-1] for x in (a, b))) for f in frames.values())
    needed = None
    if top_hit >= target:
        lo, hi = 0, highest_cost
        while lo < hi:
            mid = (lo + hi) // 2
            if bound(mid)[0] < target:
                lo = mid + 1
            else:
                hi = mid
        needed = lo
        assert bound(needed)[0] >= target and (needed == 0 or bound(needed - 1)[0] < target)
    return dict(cost=costs, budget=budget, ship_match_upper=hit, qualifying_threshold_example=cuts,
                example_budget_split=split, maximum_all_union_proposals=top_hit,
                min_cost_for_target=needed, target_ships=target, evaluated_distinct_gates=len(cached))


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def make_frames(measurements, norm, width):
    frames = {}
    for day, scopes in measurements.items():
        for scope, (graph, original, x) in scopes.items():
            ok = np.isfinite(x).any(axis=1)
            calls, short = original[ok].copy(), x[ok]
            k = np.isfinite(short[:, 0])
            assert np.isfinite(short[~k, 1]).all()
            calls[:, 0] = (calls[:, 0] - norm[0][0]) / norm[0][1]
            if width:
                evidence = np.where(k, (short[:, 0] - norm[1][0]) / norm[1][1],
                                    (short[:, 1] - norm[2][0]) / norm[2][1])
                calls[:, 0] += width * np.tanh(evidence)
            assert np.isfinite(calls[:, 0]).all()
            frames.setdefault(scope, {})[day] = Frame(graph, calls, (~k).astype(int))
    return frames


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    ref = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joint_measured_rd_rerank/union_rank.py")))
    prior_path = PUBLIC / "west_joint_measured_rd_rerank/lock.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    strict = prior["methods"]["k_first"]["strict"]
    width, norm, cut = strict["width"], prior["norm"], strict["point"]["threshold"]
    early_dates, late_dates = tuple(r.wind["EARLY"]), tuple(r.wind["LATE"])
    assert early_dates + late_dates == ref.SHORT.DATES
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    early = make_frames({d: ref.measure(r, cfar, project, data, d, ("full",)) for d in early_dates}, norm, width)["full"]
    single = observed(early, (cut, cut), n, area)
    assert (single["tp"], single["fp"], single["breakdown"]) == (
        strict["point"]["tp"], strict["point"]["fp"], strict["point"]["breakdown"])
    separate = select_calibration(early, n, area)
    # Fail fast if the proposed family does not contain the exact pooled rule.
    assert separate["selected"]["tp"] >= single["tp"]
    lock = dict(early_dates=early_dates, regimes=REGIMES, pooled=single, pooled_threshold=cut,
                distinct=separate, source_lock_sha256=hash_file(prior_path),
                protocol_sha256=hash_file(HERE / "PROTOCOL_ZH.md"),
                weights_refitted=False, late_access_before_lock=False)
    save(output / "lock.json", lock)
    print("July", single["tp"], single["fp"], separate["selected"]["tp"],
          separate["selected"]["fp"], separate["exact_enumerated_pairs"], flush=True)
    late = make_frames({d: ref.measure(r, cfar, project, data, d, tuple(r.engine.SCOPES))
                        for d in late_dates}, norm, width)
    reference = json.loads((PUBLIC / "west_joint_measured_rd_rerank/results.json").read_text(encoding="utf-8"))
    scopes = {}
    for scope, (area, ships) in r.engine.SCOPES.items():
        observations = late[scope]
        same = observed(observations, (cut, cut), ships, area)
        expected = reference["scopes"][scope]["methods"]["k_first"]["strict"]["point"]
        assert (same["tp"], same["fp"], same["breakdown"]) == (expected["tp"], expected["fp"], expected["breakdown"])
        separated = observed(observations, separate["thresholds"], ships, area)
        bounds = {key: optimistic(observations, key, int(area // 1000), ceil(.8 * ships)) for key in BUDGETS}
        for bound in bounds.values():
            assert bound["maximum_all_union_proposals"] == sum(
                item["all_hits"] for item in reference["scopes"][scope]["upper_support"].values())
        scopes[scope] = dict(ships=ships, area=area, fixed_pooled=same, fixed_separate=separated,
                             score_threshold_optimistic=bounds)
        print(scope, "pooled", same["tp"], same["fp"], "separate", separated["tp"], separated["fp"],
              "known oracle", bounds["known"]["ship_match_upper"], bounds["known"]["min_cost_for_target"], flush=True)
    save(output/"results.json",dict(scopes=scopes, lock_sha256=hash_file(output/"lock.json"),
                                    posthoc_limits_not_operating_points=True, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="regime_threshold_verification_") as temp:
            stage = Path(temp)
            run(args.project,args.data,stage)
            keys = ("lock.json","results.json")
            assert all((stage/name).read_bytes() == (HERE/name).read_bytes() for name in keys)
        save(HERE/"verification.json", dict(byte_exact={name:hash_file(HERE/name) for name in keys},
                                            formal_confirmation_scored=False))
    else:
        assert not (HERE/"lock.json").exists()
        run(args.project,args.data,HERE)

