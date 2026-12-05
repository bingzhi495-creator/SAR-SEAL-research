"""Test July geometric association of the exact frozen RD alerts at fixed radii."""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
POLAR = PUBLIC/"dense_polar_channels"
EARLY = ("20200719","20200724")
RADII = (120,160,200,240,280)
SCOPES = ("strict","high","all")
CHARGED = ("unmatched","explicit_nonship","duplicate")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path,record):
    path.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n",
                    encoding="utf8",newline="\n")


def modified_scene(previous,positions,refs,tree,radius):
    """Rebuild the original role ordering with only the radius changed."""
    near = tree.query_ball_point(positions,radius)
    neighbors = []
    for p,ids in zip(positions,near,strict=True):
        indices = sorted(ids,key=lambda i:np.linalg.norm(refs[i]-p))
        ships = [i for i in indices if previous.events[i][0]=="ship"]
        role = {previous.events[i][0] for i in ids}
        other = "ignored" if "uncertain" in role else "explicit_nonship" if "nonship" in role else "unmatched"
        neighbors.append((ships,other))
    return replace(previous,neighbors=neighbors)


def matching(edges):
    return int(np.count_nonzero(maximum_bipartite_matching(edges,perm_type="column")>=0))


def best_distance(distances,radius):
    """Maximize one-to-one cardinality, then minimize the sum of valid distances."""
    legal = distances<=radius
    choose_rows = np.flatnonzero(legal.any(axis=1))
    local = legal[choose_rows]
    cost = np.where(local,distances[choose_rows],(len(choose_rows)+distances.shape[1]+1)*(radius+1))
    i,j = linear_sum_assignment(cost)
    keep = local[i,j]
    return choose_rows[i[keep]],j[keep]


def position_error(points,refs):
    d = points-refs
    toward = refs/np.linalg.norm(refs,axis=1)[:,None]
    east = np.column_stack((-toward[:,1],toward[:,0],np.zeros(len(toward))))
    east /= np.linalg.norm(east,axis=1)[:,None]
    north = np.cross(toward,east)
    return np.column_stack((np.linalg.norm(d,axis=1),(d*east).sum(axis=1),(d*north).sum(axis=1)))


def statistics(m):
    if not len(m):
        return None
    return dict(matched=len(m),distance_m_median=float(np.median(m[:,0])),
                distance_m_p90=float(np.quantile(m[:,0],.9)),distance_m_max=float(np.max(m[:,0])),
                east_signed_m_median=float(np.median(m[:,1])),north_signed_m_median=float(np.median(m[:,2])))


def scope_summary(graph,rows,indices,positions,refs,ship_indices,dist,full_reach,radius):
    marks = graph.mark(rows)
    counts = Counter(x[1] for x in marks)
    emitted = dist[indices]
    legal = emitted<=radius
    reach = legal.any(axis=0)
    has_ship = legal.any(axis=1)
    edges = csr_matrix(legal)
    top = matching(edges)
    row,shield = best_distance(emitted,radius)
    if top!=len(row):
        raise ValueError("Distance-optimized maximum assignment differs from graph cardinality")
    forced = 0
    for k in np.flatnonzero(reach):
        use = np.arange(edges.shape[1])!=k
        forced += matching(edges[:,use])<top
    optional = int(reach.sum())-forced
    if not (forced<=top<=reach.sum() and (top>=counts["tp"]) and optional>=0):
        raise ValueError("Mandatory maximum identity count disagrees with graph nesting")
    high = [(x[3],x[2]) for x in marks if x[1]=="tp"]
    a,b = (np.array(y,dtype=int) for y in zip(*high)) if high else (np.empty(0,int),np.empty(0,int))
    greedy_e = position_error(positions[a],refs[b])
    best_e = position_error(positions[indices[row]],refs[ship_indices[shield]])
    actual_extra = sum(counts[k] for k in CHARGED)
    optimistic_extra = int(has_ship.sum())-top+counts["unmatched"]+counts["explicit_nonship"]
    if optimistic_extra!=actual_extra-(top-counts["tp"]):
        raise ValueError("Fixed emitted role-cost floor contradicts assignment")
    misses = dict(no_full_pool_neighbor=int((~full_reach).sum()),
                  only_outside_frozen_emissions=int((full_reach&~reach).sum()),
                  unmatched_despite_emitted_neighbor=int(reach.sum())-counts["tp"])
    if sum(misses.values())!=len(ship_indices)-counts["tp"]:
        raise ValueError("Missed-reference mechanisms must exhaust the set")
    result = dict(emitted=len(rows),greedy_known_matches=counts["tp"],role_counts=dict(counts),
                  greedy_charged_extras=actual_extra,maximum_one_to_one=top,
                  optimistic_min_charged_extras=optimistic_extra,
                  ships_with_any_emitted_neighbor=int(reach.sum()),mandatory_under_any_maximum=forced,
                  optional_under_maximum=optional,has_more_than_one_ship_neighbor=int((legal.sum(axis=1)>1).sum()),
                  greedy_missed_references=misses,greedy_position_error=statistics(greedy_e),
                  optimum_distance_position_error=statistics(best_e))
    return result,marks,greedy_e,best_e


def aggregation(day,errors,area,reference):
    result = {}
    count_fields = ("emitted","greedy_known_matches","greedy_charged_extras","maximum_one_to_one",
                    "optimistic_min_charged_extras","ships_with_any_emitted_neighbor",
                    "mandatory_under_any_maximum","optional_under_maximum","has_more_than_one_ship_neighbor")
    for r in RADII:
        result[r] = {}
        for s in SCOPES:
            rows = [entry[r][s] for entry in day.values()]
            combined = {field:sum(row[field] for row in rows) for field in count_fields}
            for key in ("role_counts","greedy_missed_references"):
                combined[key] = dict(sum((Counter(row[key]) for row in rows),Counter()))
            for key,label in (("greedy_position_error","greedy"),("optimum_distance_position_error","optimal")):
                combined[key] = statistics(np.vstack([f[r][s][label] for f in errors.values()]))
            tp, fp = combined["greedy_known_matches"],combined["greedy_charged_extras"]
            best, least = combined["maximum_one_to_one"],combined["optimistic_min_charged_extras"]
            combined["greedy_reference_precision"] = tp/(tp+fp) if tp+fp else None
            combined["optimistic_reference_precision"] = best/(best+least) if best+least else None
            combined["optimistic_joint_acceptance"] = bool(5*best>=4*reference and best>=9*least and 1000*least<=area)
            result[r][s] = combined
    return result


def transitions(daily_roles):
    stable = {}
    movement = {}
    identity = {}
    for s in SCOPES:
        matrices = {}
        for day,items in daily_roles.items():
            original = items[200][s]
            for r in RADII:
                cohort = items[r][s]
                if [x[3] for x in original]!=[x[3] for x in cohort]:
                    raise ValueError("Scored coordinate pools changed across fixed radii")
            matrices[day] = np.asarray([[x[1] for x in items[r][s]] for r in RADII])
        most = np.concatenate(list(matrices.values()),axis=1)
        fixed = most[:,np.all(most==most[0],axis=0)]
        stable[s] = dict(Counter(fixed[0]))
        movement[s] = {r:dict(Counter(f"{a}→{b}" for a,b in zip(most[2],most[k],strict=True)))
                       for k,r in enumerate(RADII)}
        baseline = {(d,x[2]) for d,items in daily_roles.items() for x in items[200][s] if x[1]=="tp"}
        identity[s] = {}
        for r in RADII:
            hits = {(d,x[2]) for d,items in daily_roles.items() for x in items[r][s] if x[1]=="tp"}
            identity[s][r] = dict(retained_from_200=len(hits&baseline),new=len(hits-baseline),
                                  absent_relative_to_200=len(baseline-hits))
    return stable,movement,identity


def synthetic_check():
    costs = np.array([[0.5,1.],[1.,4.],[10.,10.]])
    rows,cols = best_distance(costs,1.)
    assert rows.tolist()==[0,1] and cols.tolist()==[1,0]
    test = csr_matrix(costs<=1.)
    assert matching(test)==2


def run(project,data,out):
    synthetic_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/x) for x in ("tools_local","power_rd_projection","local_rd_input","")]
    engine = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py"))).engine
    refs,area = engine.EXPECTED_TRAIN_AND_LOCK
    cut_file = POLAR/"thresholds.json"
    source = load(cut_file)
    cut = {"strict":source["locks"]["aligned"]["cal_strict"],"high":source["locks"]["aligned"]["cal_recall80"]}
    all_rows = {day:engine.original(data,day,"full") for day in EARLY}
    if refs!=88 or area!=1230.6768 or sum(map(len,all_rows.values()))!=11012:
        raise ValueError("Unexpected July candidate bank")
    lock = out/"lock.json"
    write(lock,dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),thresholds_sha256=digest(cut_file),
                    fixed_cuts=cut,predeclared_radii_m=RADII,
                    candidate_digest={day:sha256(np.asarray(rows,dtype="<f8").tobytes()).hexdigest()
                                      for day,rows in all_rows.items()},
                    fixed_candidate_counts={day:len(rows) for day,rows in all_rows.items()},
                    reference_read_before_lock=False,formal_confirmation_scored=False))
    by_day,labels,errors,cohorts = {},{},{},{}
    for day,rows in all_rows.items():
        truth,grid = engine.references(project,data,day)
        positions = engine.sphere(rows,grid)
        initial,tree = engine.scene(rows,positions,truth)
        targets = np.asarray([p for _,p in truth])
        ship_indices = np.array(sorted(initial.ship_ids),dtype=int)
        distances = cdist(positions,targets[ship_indices])
        scopes = {s:np.flatnonzero(rows[:,0]>=t) for s,t in cut.items()}
        scopes["all"] = np.arange(len(rows))
        by_day[day],labels[day],errors[day] = {},{},{}
        by_size_roles = dict(Counter(role for role,_ in truth))
        cohorts[day] = dict(area_km2=source["calibration_dates"][day]["area_km2"],
                            reference_role_counts=by_size_roles)
        for radius in RADII:
            association = modified_scene(initial,positions,targets,tree,radius)
            if radius==200 and association.neighbors!=initial.neighbors:
                raise ValueError("Reference associations differ from registered 200 m scene")
            full_reach = (distances<=radius).any(axis=0)
            by_day[day][radius],labels[day][radius],errors[day][radius] = {},{},{}
            for name,ix in scopes.items():
                chosen = rows[ix]
                outcome,marks,greedy_err,best_err = scope_summary(association,chosen,ix,positions,targets,ship_indices,
                                                                 distances,full_reach,radius)
                if radius==200 and initial.mark(chosen)!=marks:
                    raise ValueError("The actual registered 200 m score order/marks changed")
                by_day[day][radius][name] = outcome
                labels[day][radius][name] = marks
                errors[day][radius][name] = dict(greedy=greedy_err,optimal=best_err)
        print(day,
              {size:{k:(q["greedy_known_matches"],q["greedy_charged_extras"],q["maximum_one_to_one"])
                     for k,q in item.items()} for size,item in by_day[day].items()},flush=True)
    if (sum(x["reference_role_counts"]["ship"] for x in cohorts.values())!=refs
            or not np.isclose(sum(x["area_km2"] for x in cohorts.values()),area,rtol=0,atol=1e-7)):
        raise ValueError("Changed combined July reference count or observed area")
    stable,movement,identity = transitions(labels)
    pooled = aggregation(by_day,errors,area,refs)
    first = pooled[200]
    if (first["high"]["greedy_known_matches"],first["high"]["greedy_charged_extras"],
            first["strict"]["greedy_known_matches"],first["strict"]["greedy_charged_extras"],
            first["all"]["maximum_one_to_one"])!=(71,316,2,0,80):
        raise ValueError("Previously verified July baselines did not reproduce")
    write(out/"results.json",dict(lock_sha256=digest(lock),aligned_reference_ships=refs,area_km2=area,
                                  fixed_exposure=cohorts,by_day=by_day,combined=pooled,
                                  stable_roles_all_radii=stable,transition_from_200_m=movement,
                                  greedy_identity_overlap_from_200_m=identity,
                                  formal_confirmation_scored=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    p=cli.parse_args()
    files=("lock.json","results.json")
    if any((HERE/n).exists()!=p.verify for n in files):
        raise ValueError("Use --verify to retain and reproduce the original results")
    with TemporaryDirectory(prefix="july_radius_audit_",dir=HERE) as name:
        out=Path(name)
        run(p.project,p.data,out)
        for f in files:
            if p.verify:
                if (HERE/f).read_bytes()!=(out/f).read_bytes():
                    raise ValueError(f"Independent radius recomputation differs in {f}")
            else:
                (out/f).replace(HERE/f)
        if p.verify:
            write(HERE/"verification.json",dict(byte_exact={f:digest(HERE/f) for f in files},
                                                formal_confirmation_scored=False))


if __name__=="__main__":
    main()
