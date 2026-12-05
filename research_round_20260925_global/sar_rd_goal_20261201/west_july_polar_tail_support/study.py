"""Measure actual centered range-Doppler window coverage behind the July geometric gain."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"west_july_polar_proposal_complement"
spec = spec_from_file_location("july_native_proposal_source",PARENT/"study.py")
base = module_from_spec(spec)
spec.loader.exec_module(base)

ARMS = ("real_single_union","displaced_union")
ROLES = ("unmatched","explicit_nonship")
LIMIT = 128
GAP = 50
WINDOWS = {"short":(64,17),"long":(128,33)}


def adjacency(graph,calls):
    return [graph.neighbors[i] for i in base.neighbor_slots(graph,calls)]


def maximum(anchor,incoming,n_refs):
    rows,cols = [],[]
    for i,targets in enumerate((*anchor,*incoming)):
        rows.extend([i]*len(targets))
        cols.extend(targets)
    matrix = csr_matrix((np.ones(len(rows),dtype=bool),(rows,cols)),
                        shape=(len(anchor)+len(incoming),n_refs))
    return int(np.count_nonzero(maximum_bipartite_matching(matrix,perm_type="column")>=0))


def increments(plan,coord_roles,anchor,references):
    used = []
    before = maximum(anchor,used,references)
    pivots = []
    for index in plan:
        used.append(coord_roles[index][0])
        new = maximum(anchor,used,references)
        if new!=before:
            if new!=before+1:
                raise ValueError("A single appended candidate must increase capacity by at most one")
            pivots.append((index,new))
            before = new
    return pivots,before


def controls(pool,coord_roles,triggers,old):
    where = np.arange(len(pool))
    by_distance = np.searchsorted((3.,6.),cKDTree(old[:,1:]).query(pool[:,1:])[0])
    found = {role:[] for role in ROLES}
    for role,used in found.items():
        eligible = np.array([not targets and label==role for targets,label in coord_roles])
        for i,_ in triggers:
            distance = np.abs(where-i)
            options = eligible & (by_distance==by_distance[i]) & (distance<=GAP)
            choices = np.flatnonzero(options)
            if len(choices):
                j = choices[np.argmin(distance[choices])]
                used.append((i,j))
                eligible[j] = False
    return found


def summarize_day(r,project,data,date,pack,previous):
    old,lanes,_,_,_ = pack
    pools = {name:lanes["near_old_pool"][name] for name in ARMS}
    all_rows = base.unique(np.vstack((old,*pools.values())))
    refs,grid = r.engine.references(project,data,date)
    graph,_ = r.engine.scene(all_rows,r.engine.sphere(all_rows,grid),refs)
    known = len(graph.events)
    if len(graph.ship_ids)!=previous["known_ships"]:
        raise ValueError("Changed July reference set")
    anchor = [hits for hits,_ in adjacency(graph,old) if hits]
    old_index = set(map(tuple,old[:,1:]))
    old_ids = set().union(*map(set,anchor))
    results,checks,registry = {},[],{}
    for name,pool in pools.items():
        roles = adjacency(graph,pool)
        eligible = [i for i,(hits,_) in enumerate(roles) if hits and tuple(pool[i,1:]) not in old_index]
        pivots,full = increments(eligible,roles,anchor,known)
        recorded = previous["lanes"]["near_old_pool"][name]["all_candidates_capacity"]
        if full!=recorded["maximum_matches"]:
            raise ValueError("Complete July complement capacity did not reproduce")
        shortlist = eligible[:LIMIT]
        pairs = controls(pool,roles,pivots,old)
        needed = sorted(set(shortlist)|{idx for v in pairs.values() for _,idx in v})
        checks.append(pool[needed])
        registry[name] = (roles,eligible,shortlist,pivots,pairs,full)
    points = base.unique(np.vstack(checks))
    supported = {}
    for window,(pulses,columns) in WINDOWS.items():
        mask = base.support_only(r,project,data,date,points[:,1:],pulses=pulses,columns=columns)
        supported[window] = set(map(tuple,points[mask,1:]))
    for name,pool in pools.items():
        roles,eligible,shortlist,pivots,pairs,full = registry[name]
        result = dict(all_geometry_capacity=full,candidate_rows_with_ship_neighbor=len(eligible),
                      checked_candidate_rows=len(shortlist),unchecked_candidate_rows=len(eligible)-len(shortlist),
                      first_gains=[],matched_control={})
        for idx,target in pivots:
            key = tuple(pool[idx,1:])
            measured = idx in shortlist
            result["first_gains"].append(dict(raw_archive_rank=int(idx+1),geometric_capacity=target,
                                              window={w:key in s if measured else None for w,s in supported.items()}))
        for name_window,accepted in supported.items():
            rows = [roles[i][0] for i in shortlist if tuple(pool[i,1:]) in accepted]
            ids = set().union(*map(set,rows))
            result[name_window] = dict(supported_candidate_rows=len(rows),maximum_matches=maximum(anchor,rows,known),
                                        previously_unreachable_ship_neighbors=len(ids-old_ids))
        for role,pairing in pairs.items():
            result["matched_control"][role] = dict(
                count=len(pairing),rank_separation=[int(abs(i-j)) for i,j in pairing],
                windows={w:sum(tuple(pool[j,1:]) in accepted for _,j in pairing) for w,accepted in supported.items()},
                paired_gain_rows_windows={
                    w:sum(i in shortlist and tuple(pool[i,1:]) in accepted for i,_ in pairing)
                    for w,accepted in supported.items()},
                paired_gain_rows_measured=sum(i in shortlist for i,_ in pairing))
        results[name] = result
    original = maximum(anchor,[],known)
    if original!=previous["original_geometry_capacity"]:
        raise ValueError("Changed original candidate capacity")
    print(date,results,flush=True)
    return dict(original_maximum=original,unique_candidate_positions_checked=len(points),arms=results)


def run(project,data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/x) for x in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(base.PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    source_lock = base.read(PARENT/"lock.json")
    source_result = base.read(PARENT/"results.json")
    outcomes = {}
    for date in base.DAYS:
        pack = base.prepare(r,project,data,date,source_lock["original_cutoffs"]["raw_high"])
        if json.loads(json.dumps(pack[-1]))!=source_lock["by_day"][date]:
            raise ValueError("Did not reproduce published candidate support")
        outcomes[date] = summarize_day(r,project,data,date,pack,source_result["by_date"][date])
    combined = {}
    for arm in ARMS:
        combined[arm] = {w:sum(d["arms"][arm][w]["maximum_matches"] for d in outcomes.values()) for w in WINDOWS}
        combined[arm]["all_geometry"] = sum(d["arms"][arm]["all_geometry_capacity"] for d in outcomes.values())
    return dict(protocol_sha256=base.sha(HERE/"PROTOCOL_ZH.md"),
                upstream_result_sha256=base.sha(PARENT/"results.json"),
                baseline_capacity=sum(d["original_maximum"] for d in outcomes.values()),
                combined_capacity=combined,by_day=outcomes,
                label_conditioned_feasibility_only=True,new_model_training_executed=False,
                formal_confirmation_scored=False)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("project",type=Path)
    cmd.add_argument("data",type=Path)
    cmd.add_argument("--verify",action="store_true")
    args = cmd.parse_args()
    destination = HERE/"results.json"
    if destination.exists()!=args.verify:
        raise ValueError("Use --verify to reproduce the published support and ranking receipts")
    result = run(args.project,args.data)
    body = (json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf8")
    if args.verify:
        if destination.read_bytes()!=body:
            raise ValueError("Independent July tail audit differs")
        base.write(HERE/"verification.json",dict(byte_exact={"results.json":sha256(body).hexdigest()},
                                                 formal_confirmation_scored=False))
    else:
        destination.write_bytes(body)


if __name__=="__main__":
    main()
