"""Late ordinary West bound by old dual-pol K-CFAR and short-VH measurement regimes."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_short_vh_support"))
from fallback_roles import counted, EXPECTED, ROLES
from short_support import BASE, DATES, measure_support

REGIMES = ("neither", "k_only", "short_only", "both")
WIDTHS = ((64, 17), (48, 17))
TARGET = {"full": 132, "sub": 26}
BUDGET = {"full": 3, "sub": 0}


@dataclass
class Frame:
    graph: object
    calls: np.ndarray
    high: np.ndarray
    regime: np.ndarray

    def __post_init__(self):
        associations = [self.graph.neighbors[self.graph.order[tuple(row[1:])]] for row in self.calls]
        self.ship_neighbor = np.array([bool(ships) for ships, _ in associations])
        self.known_nonship = np.array([not ships and label == "explicit_nonship" for ships, label in associations])

    def capacity(self, mask):
        return BASE.capacity(self.graph, self.calls, mask & self.ship_neighbor)


def policy_limits(frames, handled, kept, target):
    known_nonships, high_capacity, available_capacity = 0, 0, 0
    for f in frames:
        individual = np.isin(f.regime, handled)
        coarse = np.isin(f.regime, kept) & f.high
        known_nonships += int((coarse & f.known_nonship).sum())
        high_capacity += f.capacity((individual & f.high) | coarse)
        available_capacity += f.capacity(individual | coarse)
    # The proposals matchable to different reference ships form a transversal matroid.
    # Thus a maximum match within the high bank can extend one lower proposal at a time.
    promotions = max(0, target - high_capacity) if available_capacity >= target else None
    return dict(known_nonships=known_nonships, high_capacity=high_capacity,
                available_capacity=available_capacity, min_existing_lower_promotions=promotions)


def subsets(group):
    return tuple(part for length in range(len(group) + 1) for part in combinations(group, length))


def labels(regimes):
    return [REGIMES[k] for k in regimes]


def tag(regimes):
    return "+".join(labels(regimes)) or "none"


def frame_group_stats(frame):
    calls = frame.calls[frame.high]
    rank = np.argsort(-calls[:, 0], kind="stable")
    marked = frame.graph.mark(calls)
    np.testing.assert_array_equal(np.flatnonzero(frame.high)[rank], [obs[3] for obs in marked])
    roles = np.array([obs[1] for obs in marked])
    np.testing.assert_array_equal(frame.known_nonship[frame.high][rank], roles == "explicit_nonship")
    stats = {}
    for mode in range(len(REGIMES)):
        rows = frame.regime == mode
        stats[REGIMES[mode]] = dict(original_high_roles=counted(roles, rows[frame.high][rank]),
                                   original_high_ship_upper=frame.capacity(rows & frame.high),
                                   original_lower_ship_neighbor_rows=int((rows & ~frame.high & frame.ship_neighbor).sum()),
                                   original_lower_ship_upper=frame.capacity(rows & ~frame.high))
    return stats


def read_day(r, cfar, project, data, day):
    originals = {s: r.engine.original(data, day, s) for s in r.engine.SCOPES}
    graphs, tested = {}, {}
    for scope, calls in originals.items():
        graph, _, _ = cfar.attach(r, data, project, day, scope, (calls, calls, None), False)
        graphs[scope] = graph
        # All original alerts are required for the nonship cost. Lower rows without
        # a ship neighbor cannot improve an identity oracle, so skip their waveform reads.
        lower_eligible = np.array([bool(a[0]) for a in graph.neighbors])
        tested[scope] = (calls[:, 0] >= r.CUT) | lower_eligible
    rows_for_measurement = {s: calls[tested[s]] for s, calls in originals.items()}
    k_values, _ = cfar.measure(r, data, day, rows_for_measurement)
    positions, inverse = np.unique(np.vstack([a[:, 1:] for a in rows_for_measurement.values()]).astype(int),
                                   axis=0, return_inverse=True)
    _, short, _ = measure_support(r, project, data, day, positions)
    frames = {f"{p}x{b}": {} for p, b in WIDTHS}
    cursor = 0
    for s, calls in originals.items():
        examined = rows_for_measurement[s]
        idx = inverse[cursor:cursor + len(examined)]
        cursor += len(examined)
        np.testing.assert_array_equal(examined[:, 1:], positions[idx])
        k_support = np.isfinite(k_values[s]).all(axis=1)
        for p, b in WIDTHS:
            vh_support = short[p, b]["finite_nonzero"][idx]
            regime = np.full(len(calls), -1, dtype=np.int8)
            regime[tested[s]] = k_support.astype(np.int8) + 2 * vh_support
            frame = Frame(graphs[s], calls, calls[:, 0] >= r.CUT, regime)
            np.testing.assert_array_equal(tested[s], frame.high | frame.ship_neighbor)
            frames[f"{p}x{b}"][s] = frame
    print(day, "all alerts plus lower ship-neighbor queries", {s: int(m.sum()) for s, m in tested.items()}, flush=True)
    return frames


def best(rows, goal, scope):
    if goal == "min_promotions":
        key = lambda row: (row[scope]["min_existing_lower_promotions"], row[scope]["known_nonships"],
                           -row[scope]["high_capacity"])
    else:
        key = lambda row: (-row[scope][goal], row[scope]["known_nonships"])
    return min(rows, key=key) if rows else None


def summarize_policies(frames, handled):
    records = []
    for kept in subsets(tuple(k for k in range(len(REGIMES)) if k not in handled)):
        row = {s: policy_limits(by_scope, handled, kept, TARGET[s]) for s, by_scope in frames.items()}
        records.append({"coarse_keep": labels(kept), **row})
    budget_ok = {s: [x for x in records if x[s]["known_nonships"] <= BUDGET[s]] for s in TARGET}
    joint_ok = [x for x in budget_ok["full"] if x["sub"]["known_nonships"] <= BUDGET["sub"]]
    joint_feasible = [x for x in joint_ok if all(x[s]["min_existing_lower_promotions"] is not None for s in TARGET)]
    return dict(handled=labels(handled), policies=records,
                best_independent={s: {"high": best(budget_ok[s], "high_capacity", s),
                                      "available": best(budget_ok[s], "available_capacity", s),
                                      "min_promotions": best([x for x in budget_ok[s]
                                                              if x[s]["min_existing_lower_promotions"] is not None],
                                                             "min_promotions", s)} for s in TARGET},
                simultaneous_feasible_policies=joint_feasible,
                simultaneous_high_only_feasible_policies=[x for x in joint_feasible
                                                           if all(x[s]["min_existing_lower_promotions"] == 0 for s in TARGET)])


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "dense_later_replay", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    if tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) != DATES:
        raise ValueError("ordinary acquisition whitelist changed")
    days = {day: read_day(r, cfar, project, data, day) for day in DATES[2:]}
    by_width = {}
    for width in next(iter(days.values())):
        scoped = {s: [day[width][s] for day in days.values()] for s in TARGET}
        stats = {day: {s: frame_group_stats(source[width][s]) for s in TARGET} for day, source in days.items()}
        full_groups = [g for s in stats.values() for g in s["full"].values()]
        actual = {role: sum(g["original_high_roles"][role] for g in full_groups) for role in ROLES}
        if actual != dict(EXPECTED):
            raise ValueError("ordinary reference roles no longer reproduce")
        old_only = sum(g["original_high_roles"]["explicit_nonship"] for day in stats.values()
                       for name, g in day["full"].items() if name in ("neither", "short_only"))
        if old_only != 36:
            raise ValueError("old CFAR exact nonship fallback did not reproduce with extra lower rows measured")
        by_width[width] = dict(by_day=stats,
                               measured_regime_policies={tag(h): summarize_policies(scoped, h) for h in subsets((1, 2, 3))},
                               missing_support_high_only_repair=high_only_missing_repair(scoped))
    return dict(ordinary_dates=list(days), original_cut=r.CUT, target=TARGET, known_nonship_budget=BUDGET,
                lower_proposals_measured_only_if_eligible_ship_neighbor=True,
                unknown_and_duplicate_not_charged=True, same_coarse_policy_both_scopes=True,
                matched_capacity_relaxed_separately_by_scope=True, per_row_persisted=False,
                waveform_downloaded=False, formal_confirmation_scored=False, by_width=by_width)


def high_only_missing_repair(scoped):
    # This arm hypothesizes an additional source *only* for existing original-high
    # alerts missing both inputs. All other policy rules remain as declared.
    restricted = {s: [Frame(f.graph, f.calls, f.high, np.where((f.regime == 0) & ~f.high, -1, f.regime))
                      for f in frames] for s, frames in scoped.items()}
    return {tag(h): summarize_policies(restricted, h) for h in ((0, 1, 3), (0, 1, 2, 3))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    result = run(args.project, args.data)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
