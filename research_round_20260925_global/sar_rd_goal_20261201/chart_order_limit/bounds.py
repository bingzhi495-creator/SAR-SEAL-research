"""Minimum cost of retaining chart-wise ground-score prefixes, with global one-to-one matching."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import os
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DAYS = ("20200824", "20200910")
SHIP, EXPLICIT, UNKNOWN, IGNORE = range(4)


@dataclass
class Scene:
    day: str
    score: np.ndarray
    owner: np.ndarray
    kind: np.ndarray
    neighbors: list
    ship_count: int
    area: float
    points: np.ndarray
    events: list


def load(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path.insert(0, str(project / "dense_later_replay"))
    from grid import scan
    scan.geolibs()
    sys.path.insert(0, str(project / "multidate_dense_control"))
    from assess import reference_sets
    previous = HERE.parent / "native_rd_chart_rerank"
    published = json.loads((previous / "results.json").read_bytes())
    assoc = json.loads((previous / "association_late.json").read_bytes())
    cache = data / previous.name / "derived"
    scenes = defaultdict(list)
    for day in DAYS:
        scopes, aff, inv = reference_sets(day, data)
        for scope, original in (("full", "full_supported"), ("sub", "external_supported")):
            ref, area = scopes[original]
            key = day + "_" + scope
            ref_info = published["reference"][key]
            assert Counter(k for k, _ in ref) == ref_info["roles"] and abs(area-ref_info["area_km2"]) < 1e-8
            with np.load(cache / (key+"_scores.npz")) as z:
                calls = z["base"]
            with np.load(cache / (key+"_association.npz")) as z:
                owner, eff = z["selected"], z["valid"]
            with np.load(data / "paired_dense_teacher" / (day + ("_sub" if scope == "sub" else "") + "_calls.npz")) as z:
                assert np.array_equal(calls, z["ordinary"])
            assert np.all(np.diff(calls[:, 0]) <= 0) and len(np.unique(calls[:, 1:], axis=0)) == len(calls)
            assert len(owner) == len(calls) and (owner >= 0).all() and (eff >= 1).all()
            assert (eff>1).sum() == assoc[key]["multiple_valid_choices"]
            lon, lat = np.deg2rad(inv.transform(*(aff*(calls[:, 2]+.5, calls[:, 1]+.5))))
            xyz = 6371008.8*np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))
            refs = np.array([x for _, x in ref])
            roles = np.array([k for k, _ in ref])
            known = np.flatnonzero(roles == "ship")
            ship_index = {int(k): i for i, k in enumerate(known)}
            neighbors, kinds = [], []
            for x, ids in zip(xyz, cKDTree(refs).query_ball_point(xyz, 200)):
                near = sorted(ids, key=lambda j: np.linalg.norm(x-refs[j]))
                ships = [ship_index[j] for j in near if j in ship_index]
                neighbors.append(ships)
                kinds.append(SHIP if ships else IGNORE if np.any(roles[near] == "uncertain")
                             else EXPLICIT if near else UNKNOWN)
            scenes[scope].append(Scene(day, calls[:, 0].astype("f8"), owner, np.asarray(kinds),
                                       neighbors, len(known), area, xyz, ref))
    return scenes, published


def describe(scene):
    counts = Counter()
    ships_by_chart = defaultdict(set)
    for chart in np.unique(scene.owner):
        indices = np.flatnonzero(scene.owner == chart)
        kinds = scene.kind[indices]
        ship_scores = scene.score[indices[kinds == SHIP]]
        named = np.sort(scene.score[indices[kinds == EXPLICIT]])
        unknown = np.sort(scene.score[indices[kinds == UNKNOWN]])
        counts["assigned_charts"] += 1
        counts["with_ship_touch"] += int(bool(len(ship_scores)))
        counts["with_explicit"] += int(bool(len(named)))
        counts["with_unknown"] += int(bool(len(unknown)))
        counts["with_ship_and_explicit"] += int(bool(len(ship_scores) and len(named)))
        counts["with_ship_and_unknown"] += int(bool(len(ship_scores) and len(unknown)))
        counts["with_ship_and_both"] += int(bool(len(ship_scores) and len(named) and len(unknown)))
        for name, others in (("explicit", named), ("unknown", unknown)):
            counts["pairs_"+name] += len(ship_scores)*len(others)
            lo = np.searchsorted(others, ship_scores, side="left")
            hi = np.searchsorted(others, ship_scores, side="right")
            counts["ties_"+name] += int(np.sum(hi-lo))
            counts["strictly_ahead_"+name] += int(np.sum(len(others)-hi))
            counts["charts_with_ahead_"+name] += int(np.any(hi<len(others)))
        for i in indices[kinds == SHIP]:
            for ref in scene.neighbors[i]:
                ships_by_chart[ref].add(int(chart))
    counts.update(dict(candidates=len(scene.score), ship_neighbor_candidates=int((scene.kind == SHIP).sum()),
                       explicit_candidates=int((scene.kind == EXPLICIT).sum()),
                       unknown_candidates=int((scene.kind == UNKNOWN).sum()), ignored_candidates=int((scene.kind == IGNORE).sum()),
                       reachable_by_geometry=len(ships_by_chart),
                       references_with_calls_on_multiple_charts=sum(len(v)>1 for v in ships_by_chart.values()),
                       candidates_touching_multiple_ships=sum(len(v)>1 for v in scene.neighbors)))
    return dict(counts)


def greedy(scenes, offsets, threshold=0):
    from score_ground import mark_scene
    counts = Counter()
    for scene, bias in zip(scenes, offsets):
        before = counts.copy()
        adjusted = scene.score + bias[scene.owner]
        chosen = np.flatnonzero(adjusted >= threshold)
        order = chosen[np.argsort(-adjusted[chosen], kind="stable")]
        seen = set()
        for i in order:
            if scene.kind[i] != SHIP:
                counts[{EXPLICIT:"explicit_nonship", UNKNOWN:"unmatched", IGNORE:"ignored"}[scene.kind[i]]] += 1
                continue
            match = next((ref for ref in scene.neighbors[i] if ref not in seen), None)
            if match is None:
                counts["duplicate"] += 1
            else:
                seen.add(match)
                counts["tp"] += 1
        source_rows = [(adjusted[i],scene.points[i],"mosaic") for i in chosen]
        marks, merged = mark_scene(scene.events,source_rows)
        assert merged == 0 and counts-before == Counter(kind for _,kind in marks)
    return {k:counts[k] for k in ("tp","explicit_nonship","unmatched","duplicate","ignored")}


def stages(scenes):
    # Between two ship-touching score groups, all intervening reports are prerequisites
    # for the second group. Trailing reports after the final ship cannot decrease cost.
    steps, edges, predecessors = [], [], []
    ship_offset = 0
    for day_idx, scene in enumerate(scenes):
        for chart in np.unique(scene.owner):
            indices = np.flatnonzero(scene.owner == chart)
            previous = None
            incurred = Counter()
            for score, group in groupby(indices, key=lambda i: scene.score[i]):
                group = list(group)
                incurred.update(scene.kind[group].tolist())
                touched = [i for i in group if scene.neighbors[i]]
                if not touched:
                    continue
                s = len(steps)
                steps.append((day_idx, int(chart), float(score), incurred[SHIP]+incurred[EXPLICIT]+incurred[UNKNOWN],
                              incurred[EXPLICIT]))
                if previous is not None:
                    predecessors.append((previous, s))
                previous = s
                for i in touched:
                    edges.append((s, [ship_offset+j for j in scene.neighbors[i]]))
                incurred = Counter()
        ship_offset += scene.ship_count
    return steps, edges, predecessors


def solve(scenes, target, explicit):
    steps, groups, predecessors = stages(scenes)
    nstage = len(steps)
    nedges = sum(len(refs) for _, refs in groups)
    nvar = nstage + nedges
    row_index, col_index, coef, upper = [], [], [], []
    def row(att, rhs):
        row_index.extend([len(upper)]*len(att))
        col_index.extend(x for x, _ in att)
        coef.extend(v for _, v in att)
        upper.append(rhs)
    for a, b in predecessors:
        row([(b, 1), (a, -1)], 0)
    adjacent = defaultdict(list)
    j = nstage
    for stage, refs in groups:
        row([(stage,-1)]+[(k,1) for k in range(j,j+len(refs))], 0)
        for ref in refs:
            adjacent[ref].append(j)
            j += 1
    for links in adjacent.values():
        row([(k,1) for k in links], 1)
    row([(k,-1) for k in range(nstage,nvar)], -target)
    A = coo_matrix((coef,(row_index,col_index)),shape=(len(upper),nvar)).tocsc()
    objective = np.r_[[s[4 if explicit else 3] for s in steps], np.full(nedges,0 if explicit else -1)]
    res = milp(objective, integrality=np.ones(nvar), bounds=Bounds(0.,1.),
               constraints=LinearConstraint(A,-np.inf,upper), options={"mip_rel_gap":0.,"time_limit":120})
    if not res.success or res.mip_gap > 1e-7:
        raise RuntimeError(str(res.message))
    bits = np.rint(res.x).astype(int)
    optimum = int(np.rint(res.fun))
    assert np.max(np.abs(res.x-bits))<1.e-6 and np.all(A @ bits <= upper)
    assert int(objective @ bits)==optimum and abs(res.mip_dual_bound-optimum)<1.e-6
    offsets = [np.full(int(v.owner.max())+1,-v.score.max()-1) for v in scenes]
    for bit,(day,chart,cut,_,_) in zip(bits[:nstage],steps):
        if bit:
            offsets[day][chart] = -cut
    counts = greedy(scenes, offsets)
    cost = counts["explicit_nonship"] if explicit else sum(counts[k] for k in ("explicit_nonship","duplicate","unmatched"))
    return dict(proven_lower=optimum, integer_dual_bound=float(res.mip_dual_bound),
                recovered_greedy_counts=counts, recovered_cost=cost,
                equal_feasible_upper_bound=bool(counts["tp"]>=target and cost==optimum),
                service=dict(binary_prefix_stages=nstage,binary_matching_edges=nedges,matching_candidates=len(groups),
                             optimizer_match_count=int(bits[nstage:].sum()),solver_nodes=int(res.mip_node_count)))


def main(project, data):
    scenes_by_scope, original = load(project,data)
    output = {}
    for scope, scenes in scenes_by_scope.items():
        ref = original["pooled"][scope]
        target = (4*ref["ships"]+4)//5
        original_point = ref["models"]["base"]["ranking"]["first_group_at_recall80"]
        original_counts = greedy(scenes,[np.zeros(int(s.owner.max())+1) for s in scenes],original_point["threshold"])
        assert all(n==original_point["breakdown"].get(k,0) for k,n in original_counts.items())
        daily = {s.day:describe(s) for s in scenes}
        totals = Counter()
        for values in daily.values():
            totals.update(values)
        output[scope] = dict(ships=ref["ships"], target=target, area_km2=ref["area_km2"], extras_budget=ref["integer_extra_budget"],
                             uniform_cut_counts=original_counts, by_day=daily, group_totals=dict(totals),
                             all_extras=solve(scenes,target,False), explicit_only=solve(scenes,target,True))
    (HERE / "results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    a = p.parse_args()
    main(a.project,a.data)
