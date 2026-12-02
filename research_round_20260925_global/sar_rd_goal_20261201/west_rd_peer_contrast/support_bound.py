"""An optimistic group envelope given each real peer feature's observed support."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from peer import HERE, PUBLIC, load
from study_budget import EDGE, LATE, SCOPES, audit, original, scene_for, save, two_dates
sys.path.insert(0, str(PUBLIC / "west_alarm_group_resolution"))
from audit_groups import Alarm, frontier, group_counts


def groups(data, project, scope, preset, catalogue):
    results = []
    for day in LATE:
        bank = load(data, project, day, scope)
        origin = audit.origin(data, day, original(data, day, "full"))
        refs = audit.references(project, data, day, origin)[scope]
        scene = scene_for(bank.calls, refs, origin)
        hist = two_dates(project, scene.positions)
        passes = bank.calls[:, 0] >= preset["threshold"]
        if catalogue:
            passes &= ~hist
        rows = np.flatnonzero(passes)
        obs = scene.mark(bank.calls[rows])
        assert Counter(item[1] for item in obs) == preset["days"][day]
        edges = cKDTree(scene.positions[rows]).query_pairs(400.+1e-6, output_type="ndarray")
        adjacency = csr_matrix((np.ones(len(edges)), (edges[:,0],edges[:,1])), shape=(len(rows),len(rows)))
        n, assignments = connected_components(adjacency, directed=False)
        for j in range(n):
            idx = rows[assignments == j]
            alarms = [Alarm(day, scene.positions[i], tuple(scene.neighbors[i][0]), scene.neighbors[i][1]) for i in idx]
            results.append((alarms, dict(measured=bank.measured[idx], local=bank.peer_count[idx] >= 3,
                                          shared=bank.supported[idx])))
    return results


def score(groups, target, budget):
    raw = [group_counts(a) for a,_ in groups]
    old = frontier([(x["ships"],x["extra"]) for x in raw], target, budget)
    mixed = [i for i,g in enumerate(raw) if g["ships"] and g["extra"]]
    all_views = {}
    for kind in ("measured","local","shared"):
        after, count, verified, useful = [], [], 0, 0
        for i, ((alarms, masks), facts) in enumerate(zip(groups,raw,strict=True)):
            allowed = masks[kind]
            mandatory = [a for a,use in zip(alarms,allowed,strict=True) if not use]
            free = [a for a,use in zip(alarms,allowed,strict=True) if use]
            minimum = group_counts(mandatory)["extra"]
            after.append((facts["ships"],minimum))
            if i in mixed:
                count.append(int(allowed.sum()))
                useful += int(minimum < facts["extra"])
                if len(free) <= 12:
                    viable = []
                    for m in range(len(free)+1):
                        viable.extend(group_counts(mandatory+list(xs)) for xs in combinations(free,m))
                    assert min(r["extra"] for r in viable if r["ships"] == facts["ships"]) == minimum
                    verified += 1
        f = frontier(after,target,budget)
        all_views[kind] = dict(total_supported_in_mixed_groups=sum(count), groups_with_any_support=sum(c>0 for c in count),
          groups_with_oracle_removal_gain=useful, brute_force_mixed_groups_verified=verified,
          max_ships_at_budget=f["max_ships_whole_groups_by_extra"][budget],
          min_extra_at_target=f["min_extra_whole_groups_at_target"])
    return dict(mixed_groups=len(mixed), baseline=old, optional_supported_only=all_views)


def run(data,project):
    baseline = audit.read(EDGE / "results.json")["scopes"]
    finished = {}
    for scope,(area,n) in SCOPES.items():
        target, budget = (4*n+4)//5, int(area//1000)
        scores = {}
        for method in ("original","catalogue"):
            preset=baseline[scope]["methods"][method]["locked"]["cal_recall80"]
            families=groups(data,project,scope,preset,method=="catalogue")
            scores[method]=score(families,target,budget)
        finished[scope]=dict(target=target,budget=budget,cases=scores)
    assert finished["full"]["cases"]["catalogue"]["baseline"]["max_ships_whole_groups_by_extra"][-1] == 128
    save(HERE / "support_bound.json",dict(scopes=finished,spatial_groups_radius_m=400,
        optimistic_matching_and_perfect_veto=True, uses_late_development_truth=True,
        formal_confirmation_scored=False, candidate_geometry_unchanged=True))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    run(a.data,a.project)