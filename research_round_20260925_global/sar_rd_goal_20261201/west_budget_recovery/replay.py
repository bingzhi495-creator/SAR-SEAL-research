"""Check low-budget ship retention and replay two July-locked score gates."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "range_band_randomized_control"))
import audit

DENSITY = "rd_area_tail_calibration"
TRAINED = "rd_low_false_rank"
CAL_DAYS = ("20200719", "20200724")
NATIVE = ("ordinary", "global_tail", "local_tail", "displaced_tail", "hard_tail")
SCOPES = {"full": (3207.8956, 165), "sub": (410.9172, 32)}
EXTRA = ("explicit_nonship", "unmatched", "duplicate")
MODES = ("cal_strict", "cal_recall80")


def banks(data, day, scope):
    suffix = "" if scope == "full" else "_sub"
    name = f"{day}{suffix}_calls.npz"
    with np.load(audit.ordinary(data / DENSITY / name), allow_pickle=False) as z:
        result = {key: z[key] for key in z.files}
    with np.load(audit.ordinary(data / TRAINED / name), allow_pickle=False) as z:
        np.testing.assert_array_equal(result["ordinary"], z["ordinary"])
        result["hard_tail"] = z["hard_tail"]
    return result


def read_parameters(data):
    density = audit.read(PUBLIC / DENSITY / "thresholds.json")["locks"]
    trained = audit.read(PUBLIC / TRAINED / "thresholds.json")["locks"]
    assert density["ordinary"] == trained["ordinary"]
    cuts = dict(density, hard_tail=trained["hard_tail"])
    early = [banks(data, day, "full") for day in CAL_DAYS]
    assert [len(b["ordinary"]) for b in early] == [3001, 8011]
    scales = {}
    for key in density:
        q1, q3 = np.quantile(np.concatenate([b[key][:, 0] for b in early]), [.25, .75])
        assert 0. < q3 - q1
        scales[key] = float(q3 - q1)
    return cuts, scales


def align(original, calls):
    bo = np.lexsort((original[:, 2], original[:, 1]))
    co = np.lexsort((calls[:, 2], calls[:, 1]))
    np.testing.assert_array_equal(original[bo, 1:], calls[co, 1:])
    out = np.empty(len(original))
    out[bo] = calls[co, 0]
    return out


def fused(b, cuts, scales):
    old = b["ordinary"]
    aligned = {key: align(old, b[key]) for key in ("local_tail", "displaced_tail")}
    result = {}
    for mode in MODES:
        raw = (old[:, 0] - cuts["ordinary"][mode]) / scales["ordinary"]
        for arm, scores in aligned.items():
            margin = (scores - cuts[arm][mode]) / scales[arm]
            for tag, gate, logic in (("both", np.minimum, np.logical_and),
                                     ("either", np.maximum, np.logical_or)):
                out = gate(raw, margin)
                np.testing.assert_array_equal(out >= 0., logic(raw >= 0., margin >= 0.))
                result[f"{arm}_{mode}_{tag}"] = np.column_stack((out, old[:, 1:]))
    return result


@dataclass
class Scene:
    positions: np.ndarray
    events: list
    neighbors: list
    order: dict

    def mark(self, values):
        seen = set()
        obs = []
        for score, r, c in values[np.argsort(-values[:, 0], kind="stable")]:
            idx = self.order[(r, c)]
            refs, other = self.neighbors[idx]
            pick = next((j for j in refs if j not in seen), None)
            if pick is not None:
                seen.add(pick)
            obs.append((float(score), "tp" if pick is not None else ("duplicate" if refs else other),
                        pick, idx))
        return obs

    @property
    def ship_ids(self):
        return {i for i, (role, _) in enumerate(self.events) if role == "ship"}

    def potential(self, indexes):
        return {j for i in indexes for j in self.neighbors[i][0]}


def scene_for(base, events, origin):
    points = audit.inverse_utm(audit.points(base, origin))
    coords = {tuple(row[1:]): i for i, row in enumerate(base)}
    assert len(coords) == len(base)
    xyz = np.array([pt for _, pt in events])
    near = []
    for pt, ids in zip(points, cKDTree(xyz).query_ball_point(points, 200.), strict=True):
        nearest = sorted(ids, key=lambda k: np.linalg.norm(xyz[k] - pt))
        ship = [k for k in nearest if events[k][0] == "ship"]
        roles = {events[k][0] for k in ids}
        other = "ignored" if "uncertain" in roles else ("explicit_nonship" if "nonship" in roles else "unmatched")
        near.append((ship, other))
    return Scene(points, events, near, coords)


def curve(observed, limit, target):
    rows = sorted((x for obs in observed.values() for x in obs), key=lambda x: -x[0])
    s = np.array([x[0] for x in rows])
    role = np.array([x[1] for x in rows])
    end = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    ranks = s[end]
    tp = np.cumsum(role == "tp")[end]
    fp = np.cumsum(np.isin(role, EXTRA))[end]
    result = {}
    for key, admissible in (("area", (tp > 0) & (fp <= limit)),
                            ("area_precision90", (tp > 0) & (fp <= limit) & (tp >= 9 * fp))):
        selection = np.flatnonzero(admissible)
        result[key] = float(ranks[selection[np.argmax(tp[selection])]]) if len(selection) else None
    at_target = np.flatnonzero(tp >= target)
    result["at_target"] = float(ranks[at_target[0]]) if len(at_target) else None
    return result


def snapshot(observed, scenes, cut):
    counts = Counter()
    daily = {}
    selected = {}
    for day, obs in observed.items():
        chosen = [] if cut is None else [x for x in obs if x[0] >= cut]
        hit = {j for _, _, j, _ in chosen if j is not None}
        current = Counter(k for _, k, _, _ in chosen)
        counts.update(current)
        bank = scenes[day]
        geometry = bank.potential(range(len(bank.neighbors)))
        passing = bank.potential(row for _, _, _, row in chosen)
        assert hit <= passing <= geometry <= bank.ship_ids
        daily[day] = dict(role_counts=dict(current), no_candidate=len(bank.ship_ids - geometry),
                          only_below_threshold=len(geometry - passing), eligible_unassigned=len(passing - hit))
        selected[day] = dict(hits=hit, rows={row for _, _, _, row in chosen},
                             extra={row for _, kind, _, row in chosen if kind in EXTRA})
    return dict(cut=cut, tp=counts["tp"], fp=sum(counts[k] for k in EXTRA),
                breakdown=dict(counts), days=daily), selected


def turnover(baseline, method, scenes):
    result = {}
    for day, base in baseline.items():
        new = method[day]
        old_hits, new_hits = base["hits"], new["hits"]
        result[day] = dict(retained=len(old_hits & new_hits), recovered=len(new_hits - old_hits),
                           lost=len(old_hits - new_hits), neither=len(scenes[day].ship_ids - (old_hits | new_hits)),
                           extra_retained=len(base["extra"] & new["extra"]),
                           extra_removed=len(base["extra"] - new["extra"]),
                           extra_added=len(new["extra"] - base["extra"]))
    return result


def union_capacity(models, scenes):
    result = {}
    for day, scene in scenes.items():
        rows = set.union(*(arms[day]["rows"] for arms in models))
        hits = set.union(*(arms[day]["hits"] for arms in models))
        ship = {ref: col for col, ref in enumerate(sorted(scene.ship_ids))}
        row_indices, col_indices = [], []
        for row, candidate in enumerate(sorted(rows)):
            for ref in scene.neighbors[candidate][0]:
                row_indices.append(row)
                col_indices.append(ship[ref])
        adj = csr_matrix((np.ones(len(row_indices), bool), (row_indices, col_indices)),
                         shape=(len(rows), len(ship)))
        assignments = maximum_bipartite_matching(adj, perm_type="column")
        result[day] = dict(unique_alarms=len(rows), union_of_actually_matched_ships=len(hits),
                           label_guided_matching_ceiling=int((assignments >= 0).sum()))
    return result


def checks(official, scene, values, ours, cut):
    if cut is None:
        return
    choose = values[values[:, 0] >= cut]
    pts = [scene.positions[scene.order[(row, col)]] for _, row, col in choose]
    roles, merged = official(scene.events, [(float(x[0]), p, 0) for x, p in zip(choose, pts, strict=True)])
    assert not merged
    assert Counter(dict(ours)) == Counter(k for _, k in roles)


def run(data, project):
    parameters, scales = read_parameters(data)
    sys.path.insert(0, str(project))
    from score_ground import mark_scene
    prior = {q: audit.read(PUBLIC / q / "pooled.json") for q in (DENSITY, TRAINED)}
    output = {}
    for scope, (area, denom) in SCOPES.items():
        scenes, raw, observed = {}, {}, {}
        for day in audit.DAYS:
            with np.load(audit.ordinary(data / DENSITY / f"{day}_calls.npz"), allow_pickle=False) as z:
                org = z["ordinary"]
            origin = audit.origin(data, day, org)
            events = audit.references(project, data, day, origin)[scope]
            b = banks(data, day, scope)
            scene = scene_for(b["ordinary"], events, origin)
            scenes[day] = scene
            raw[day] = {**b, **fused(b, parameters, scales)}
            for key, values in raw[day].items():
                observed.setdefault(key, {})[day] = scene.mark(values)
        assert sum(len(s.ship_ids) for s in scenes.values()) == denom
        limit, target = int(area//1000), (4 * denom + 4)//5
        summaries, snapshots = {}, {}
        for arm, marks in observed.items():
            selected = curve(marks, limit, target)
            if arm in NATIVE:
                selected.update({mode: parameters[arm][mode] for mode in MODES})
            else:
                selected["frozen_pair"] = 0.
            report, tracks = {}, {}
            for key, cut in selected.items():
                if key in MODES and cut is None:
                    report[key] = None
                    continue
                record, ids = snapshot(marks, scenes, cut)
                report[key], tracks[key] = record, ids
                for day, counts in record["days"].items():
                    checks(mark_scene, scenes[day], raw[day][arm], counts["role_counts"], cut)
            summaries[arm], snapshots[arm] = report, tracks
            if arm in NATIVE:
                collection = TRAINED if arm == "hard_tail" else DENSITY
                expected = prior[collection][audit.SCOPES[scope]]["models"][arm]
                ranking = expected["ranking"]
                assert report["area"]["tp"] == ranking["max_tp_at_area_budget"]
                assert report["at_target"]["fp"] == ranking["first_group_at_recall80"]["fp"]
                for key in MODES:
                    p, actual = expected["locked"][key], report[key]
                    assert (p is None and actual is None) or (actual["tp"], actual["fp"]) == (p["tp"], p["fp"])
        compared = {}
        for key, endpoints in snapshots.items():
            base = snapshots["ordinary"]
            matched = {}
            for mode, ids in endpoints.items():
                base_mode = mode
                if mode == "frozen_pair":
                    base_mode = "cal_strict" if "_cal_strict_" in key else "cal_recall80"
                matched[mode] = turnover(base[base_mode], ids, scenes)
            compared[key] = matched
        union = union_capacity([snapshots[k]["area"] for k in ("ordinary", "local_tail", "displaced_tail", "hard_tail")], scenes)
        output[scope] = dict(area_km2=area, ships=denom, extra_budget=limit, recall_target=target, arms=summaries,
                             turnover_against_ordinary=compared, union_of_individual_area_endpoints=union)
    return dict(formal_confirmation_scored=False, july_scales=scales, july_cuts=parameters,
                previous_single_arm_endpoints_reproduced=True, benchmark_role_checks_passed=True, results=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.data, a.project), indent=2, allow_nan=False)+"\n", encoding="utf8")

