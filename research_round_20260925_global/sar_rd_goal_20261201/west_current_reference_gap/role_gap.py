"""Audit the latest fixed West roles without re-reading the coherence imagery."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0,str(PUBLIC/"west_grd_tile_recovery"))
from study_edge import LATE, ORIGINAL_HIGH, SCOPES, audit, original, scene_for, two_dates

NONS = "explicit_nonship"
UNKNOWN = "unmatched"
RADII = (200,400,800)


@dataclass
class Day:
    calls: np.ndarray
    rows: np.ndarray
    scene: object
    roles: np.ndarray
    target: dict

    @property
    def xyz(self):
        return self.scene.positions[self.rows]

    @property
    def scores(self):
        return self.calls[self.rows,0]


def read_parent(data, project, scope, day, target):
    calls = original(data,day,scope)
    origin = audit.origin(data,day,original(data,day,"full"))
    refs = audit.references(project,data,day,origin)[scope]
    graph = scene_for(calls,refs,origin)
    mask = (calls[:,0]>=ORIGINAL_HIGH) & ~two_dates(project,graph.positions)
    rows = np.flatnonzero(mask)
    roles = np.asarray(["ship_neighbor" if graph.neighbors[i][0] else graph.neighbors[i][1] for i in rows])
    expected = audit.read(PUBLIC/"west_grd_tile_recovery"/"results.json")
    compare = expected["scopes"][scope]["methods"]["catalogue"]["locked"]["cal_recall80"]["days"][day]
    now = Counter(m[1] for m in graph.mark(calls[rows]))
    assert dict(now)==compare
    for role in (NONS,UNKNOWN,"ignored"):
        assert int((roles==role).sum())>=target.get(role,0)
    assert max_match(graph,rows)>=target["tp"]
    return Day(calls,rows,graph,roles,target)


def max_match(scene,row_ids):
    known = sorted(scene.ship_ids)
    by_col = {ref:i for i,ref in enumerate(known)}
    rows,cols = [],[]
    for k,source in enumerate(row_ids):
        for j in scene.neighbors[source][0]:
            rows.append(k)
            cols.append(by_col[j])
    if not rows:
        return 0
    csr = csr_matrix((np.ones(len(rows),dtype=np.int8),(rows,cols)),shape=(len(row_ids),len(known)))
    return int((maximum_bipartite_matching(csr,perm_type="column")>=0).sum())


def choose_bound(total, survivors, property_size):
    if not 0 <= survivors <= total or not 0 <= property_size <= total:
        raise ValueError("Invalid role subset size")
    return [max(0,survivors-(total-property_size)),min(survivors,property_size)]


def no_close_capacity(xyz,radius):
    edges = cKDTree(xyz).query_pairs(radius,output_type="ndarray")
    if not len(edges):
        return len(xyz),0
    k = np.repeat(np.arange(len(edges)),2)
    mat = csr_matrix((np.ones(2*len(edges)),(k,edges.ravel())),shape=(len(edges),len(xyz)))
    result = milp(c=-np.ones(len(xyz)),integrality=np.ones(len(xyz),dtype=int),
                  bounds=Bounds(0.,1.),constraints=LinearConstraint(mat,ub=1.),
                  options={"mip_rel_gap":0.})
    if not result.success or result.mip_gap > 1.e-8:
        raise RuntimeError("Exact independent-site capacity not certified")
    picked = np.rint(result.x).astype(int)
    assert (mat@picked<=1).all() and abs(-result.mip_dual_bound-picked.sum()) < 1.e-5
    return int(picked.sum()),len(edges)


def neighboring_survivors(entry):
    allocated = entry.roles==UNKNOWN
    xy = entry.xyz[allocated]
    remaining = entry.target.get(UNKNOWN,0)
    known_ship = np.asarray([p for label,p in entry.scene.events if label=="ship"])
    refs = np.stack([p for _,p in entry.scene.events])
    to_ship = cKDTree(known_ship).query(xy,k=1)[0]
    to_any_ref = cKDTree(refs).query(xy,k=1)[0]
    to_any_alert = cKDTree(entry.xyz).query(xy,k=2)[0][:,1]
    to_unknown_alert = cKDTree(xy).query(xy,k=2)[0][:,1]
    if (to_any_ref<=200.).any():
        raise ValueError("A supposedly unmatched row has an eligible original reference")
    out={}
    for radius in RADII:
        p = {"near_any_known_ship":to_ship<=radius,
             "near_any_other_parent_alert":to_any_alert<=radius,
             "near_other_unknown_parent_alert":to_unknown_alert<=radius,
             "outside_all_known_references_and_other_parent_alerts":
                  (to_any_ref>radius) & (to_any_alert>radius)}
        extent = {key:dict(parent=int(count.sum()),surviving_count_range=choose_bound(len(xy),remaining,int(count.sum())))
                  for key,count in p.items()}
        independent, edges = no_close_capacity(xy,radius)
        out[str(radius)] = dict(**extent, parent_unknown_graph_edges=edges,
                                maximum_independent_parent_sites=independent,
                                maximum_distinct_survivors_under_separation=min(independent,remaining),
                                minimum_survivors_exceeding_one_per_separated_site=max(0,remaining-independent))
    return dict(parent_count=len(xy),surviving_count=remaining,radii_m=out)


def raw_lower_bounds(entry,width):
    s = entry.scores
    return np.maximum(float(ORIGINAL_HIGH),(s.astype(float)-width).astype(s.dtype).astype(float))


def necessary_threshold(entries,width,budget,start):
    lower = [raw_lower_bounds(entry,width)[entry.roles==NONS] for entry in entries]
    candidate = np.unique(np.r_[start,np.concatenate([np.nextafter(x,np.inf) for x in lower])])
    exact_n = [e.target.get(NONS,0) for e in entries]
    past = np.array([np.searchsorted(np.sort(x),candidate,side="left") for x in lower])
    optimistic_fp = np.maximum(0,np.array(exact_n)[:,None]-past).sum(axis=0)
    starts = np.flatnonzero((candidate>=start) & (optimistic_fp<=budget))
    if not len(starts):
        raise RuntimeError("All reports should be removable at a sufficiently high cutoff")
    return float(candidate[starts[0]])


def rank_bound(entry,width,cut):
    chosen = entry.scores.astype(float)>=cut
    lower = raw_lower_bounds(entry,width)
    t = entry.target
    e = max(0,t.get(NONS,0)-int(((entry.roles==NONS)&(lower<cut)).sum()))
    tp = min(t["tp"],max_match(entry.scene,entry.rows[chosen]))
    unknown = min(t.get(UNKNOWN,0),int((chosen&(entry.roles==UNKNOWN)).sum()))
    ignored = min(t.get("ignored",0),int((chosen&(entry.roles=="ignored")).sum()))
    return dict(explicit_false_lower=e,known_ship_hits_upper=tp,
                all_distinct_unknown_hits_upper=unknown,ignored_as_distinct_hits_upper=ignored,
                duplicate_as_distinct_hits_upper=t.get("duplicate",0),
                parent_ship_reference_count=len(entry.scene.ship_ids))


def pool_rank(days):
    total = sum((Counter(d) for d in days.values()),Counter())
    known = total["known_ship_hits_upper"]
    missed = total["parent_ship_reference_count"]-known
    assumed = known+sum(total[k] for k in (
        "all_distinct_unknown_hits_upper","ignored_as_distinct_hits_upper","duplicate_as_distinct_hits_upper"))
    out = {key:total[key] for key in next(iter(days.values()))}
    return dict(**out,known_ship_misses_lower=missed,
                hopeful_new_reference_recall_upper=assumed/(assumed+missed) if assumed+missed else None)


def fixed_identity_arithmetic(result,budget):
    t = result["tp"]
    counts = result["breakdown"]
    e = counts.get(NONS,0)
    u = counts.get(UNKNOWN,0)
    d = counts.get("duplicate",0)
    i = counts.get("ignored",0)
    emitted = t+e+u+d
    assert result["fp"]==e+u+d
    return dict(known_false_floor=e,known_false_and_duplicate_floor=e+d,
                optimistic_precision_unmatched_only=(t+u)/emitted,
                optimistic_precision_unmatched_and_duplicate=(t+u+d)/emitted,
                optimistic_precision_even_if_ignored_and_duplicate_distinct=(t+u+i+d)/(emitted+i),
                explicit_nonship_actions_required_even_if_every_unknown_real=max(0,e-budget),
                explicit_nonship_actions_required_if_duplicate_remains=max(0,e+d-budget),
                unknown_actions_required_even_if_every_known_nonship_removed=max(0,u+d-budget))


def run(data,project):
    latest = audit.read(PUBLIC/"west_coherence_decay"/"results.json")
    wind = audit.read(PUBLIC/"west_wind_conditioned_tail"/"lock.json")
    width = wind["calibrated"]["catalogue_real_weather"]["selected"]["width"]
    assert width==.5
    scopes = {}
    for scope,(area,n) in SCOPES.items():
        source = latest["scopes"][scope]["fixed_gate"]["long_time_gate"]
        assert source["threshold"]==ORIGINAL_HIGH
        budget = int(area//1000)
        entries = {day:read_parent(data,project,scope,day,source["days"][day]) for day in LATE}
        rows = list(entries.values())
        threshold = necessary_threshold(rows,width,budget,ORIGINAL_HIGH)
        restrictive = {day:rank_bound(entry,width,threshold) for day,entry in entries.items()}
        baseline = {day:rank_bound(entry,width,ORIGINAL_HIGH) for day,entry in entries.items()}
        assert sum(v["explicit_false_lower"] for v in baseline.values())==source["breakdown"][NONS]
        daily_neighbor = {day:neighboring_survivors(entry) for day,entry in entries.items()}
        merged={}
        for radius in map(str,RADII):
            regimes = [d["radii_m"][radius] for d in daily_neighbor.values()]
            merged[radius] = {
                key:(np.sum([r[key]["surviving_count_range"] for r in regimes],axis=0).tolist()
                      if isinstance(regimes[0][key],dict) else sum(r[key] for r in regimes))
                for key in regimes[0]
            }
        scopes[scope] = dict(area_sq_km=area,reference_ships=n,budget=budget,
                            latest_counts=source["breakdown"],fixed_identity=fixed_identity_arithmetic(source,budget),
                            earliest_cut_compatible_with_only_explicit_false_budget=threshold,
                            stricter_score_at_necessary_cut_by_day=restrictive,
                            stricter_score_at_necessary_cut_pooled=pool_rank(restrictive),
                            latest_score_role_bounds=pool_rank(baseline),
                            unresolved_parent_geometry_by_day=daily_neighbor,unresolved_possible_locations_combined=merged)
    return dict(only_published_latest_counts_available=True, no_latest_candidate_locations_reconstructed=True,
                wind_penalty_upper=width,formal_confirmation_scored=False,scopes=scopes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    doc=json.dumps(run(a.data,a.project),indent=2,allow_nan=False)+"\n"
    path=HERE/"results.json"
    if a.check:
        assert path.read_text(encoding="utf8")==doc
    else:
        path.write_text(doc,encoding="utf8")

