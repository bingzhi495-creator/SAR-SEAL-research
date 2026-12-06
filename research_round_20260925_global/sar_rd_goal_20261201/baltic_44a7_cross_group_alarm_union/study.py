"""Reconstruct both old blind pools and score joint 44A7 physical water once."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import sleep

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
G = (1,4)
G1 = BASE/"baltic_44a7_group1_blind_water"
G4 = BASE/"baltic_44a7_group4_blind_transfer"
EXACT = BASE/"baltic_engineering_exposure_update"/"exact_danish_union.json"
BRANCHES = ("original","matched_gate")
LIMITS = (120,200,240)
SOURCE_CAP = 38_511_827


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, payload, folder):
    body = (json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    out = folder/name
    if out.exists() and out.read_bytes()!=body:
        raise ValueError(f"Replay changed locked aggregate {name}")
    if not out.exists():
        with out.open("xb") as stream:
            stream.write(body)
    return sha(out)


def support_mask(xy, in_both, other_xy, other_in_both, threshold):
    a = np.asarray(xy,dtype=float).reshape(-1,2)
    b = np.asarray(other_xy,dtype=float).reshape(-1,2)
    during = np.asarray(in_both,dtype=bool)
    keep = ~during
    alt = np.asarray(other_in_both,dtype=bool)
    if during.any() and alt.any():
        keep[during] = (cdist(a[during],b[alt]) <= threshold).any(axis=1)
    return keep


def retry(operation,*args):
    for step in range(3):
        try:
            return operation(*args)
        except OSError:
            if step == 2:
                raise
            sleep(step+1)
        except ValueError as err:
            if step==2 or not str(err).endswith((" (502)"," (503)"," (504)")):
                raise
            sleep(step+1)


def plan_sources(search, extension, prior, detector, chart):
    geometry, waves, source_plans, verified = {}, {}, {}, {}
    for g, folder in zip(G,(G1,G4),strict=True):
        old = read(folder/"prelock.json")
        if g==1:
            geo,src,n,prod,poly,grid,origin,sizes,*_ = retry(search["admission"],prior,chart)
        else:
            geo,src,n,prod,poly,grid,origin,sizes,*_ = retry(extension["admission"],search,prior,chart)
        eligible = search["native_support"](geo,n,prod,grid,origin,detector["LOS_SPEED"])
        if g==1:
            (x,domain,largest,starts,objects),_ = search["stripe"](n,eligible,sizes)
            plan = [(x,domain,largest,starts,objects,sum(sizes[k] for k in objects))]
            assert old["frozen_domain_sha256"]==search["fingerprint"](sorted(domain.items()))
            assert old["exact_objects"]==[list(o) for o in sorted((y,j,sizes[y,j]) for y,j in objects)]
        else:
            plan,_ = extension["choose"](search,n,eligible,sizes)
            for x,domain,_,_,objects,_ in plan:
                item = old["registered_stripes"][str(x)]
                assert item["geometry_and_native_window_sha256"]==search["fingerprint"](sorted(domain.items()))
                assert item["object_bytes"]==[list(o) for o in sorted((y,j,sizes[y,j]) for y,j in objects)]
        owned = set().union(*(v[1] for v in plan))
        geometry[g] = owned
        waves[g] = (geo,src,n,poly,grid,origin,sizes)
        source_plans[g] = plan
        verified[g] = dict(original_plan_sha256=sha(folder/"prelock.json"),
            cells=len(owned), objects=sum(len(v[4]) for v in plan), bytes=sum(v[5] for v in plan))
    overlap = geometry[1]&geometry[4]
    united = geometry[1]|geometry[4]
    actual = read(EXACT)
    assert len(overlap)==actual["overlapping_count"] and len(united)==actual["union_count"]
    assert sum(v["bytes"] for v in verified.values())==SOURCE_CAP
    assert sum(v["objects"] for v in verified.values())==117
    return waves, source_plans, geometry, overlap, verified


def solve(matrix, tolerance, assignment):
    if not matrix.shape[0] or not matrix.shape[1]:
        return {}
    return assignment(matrix,tolerance)


def receive(group, search, extension, detector, source, plans):
    geo,src,n,poly,grid,origin,sizes = source
    search["row_values"].__globals__["G"] = group
    records = {key:[] for key in BRANCHES}
    audits = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for plan in plans:
            a,b,receipt = extension["scan"](search,src,detector,n,plan,sizes,pool)
            records["original"].extend(a)
            records["matched_gate"].extend(b)
            audits.extend(receipt["objects"])
    final, measured = {}, {}
    for key,rows in records.items():
        final[key], measured[key] = detector["dedup"](rows)
    folder = G1 if group==1 else G4
    old = read(folder/"blind.json")
    receipt = search["fingerprint"]((final["original"],final["matched_gate"]))
    if group==1:
        assert receipt==old["blind_alarm_sha256"]
        assert measured["original"]==old["baseline_original"]
        assert measured["matched_gate"]==old["with_8dB_matched_range_gate"]
        old_objects = old["measured_Wave_objects"]
    else:
        assert receipt==old["joint_alarm_digest"]
        assert measured["original"]==old["joint_original_counts"]
        assert measured["matched_gate"]==old["joint_gate_counts"]
        old_objects = [item for stripe in old["stripe_measurement"].values() for item in stripe["objects"]]
    assert sorted(audits)==[tuple(v) for v in sorted(old_objects)]
    numeric = dict(old_alarm_summary_exact=True, old_raw_sha256_exact=True,
                   old_alarm_sha256=receipt, objects=len(audits), bytes=sum(v[2] for v in audits))
    print(group,{k:len(v) for k,v in final.items()},numeric,flush=True)
    return records,final,numeric


def xy(calls):
    return np.asarray([v[5:7] for v in calls],dtype=float).reshape(-1,2)


def grid_membership(calls, search, overlap):
    if not calls:
        return np.zeros(0,dtype=bool)
    coords = np.column_stack(search["TO_LOCAL"].transform(*xy(calls).T,direction="INVERSE"))
    ij = np.floor(coords/search["STEP"]).astype(int)
    return np.asarray([tuple(q) in overlap for q in ij],dtype=bool)


def joint(raw, final, overlap, search, detector, paired):
    views, table = {}, {}
    for key in BRANCHES:
        first, second = (final[g][key] for g in G)
        inclusive = first+second
        fast = raw[1][key]+raw[4][key]
        merged, nms = detector["dedup"](fast)
        observed = {g:grid_membership(raw[g][key],search,overlap) for g in G}
        anchor = {g:grid_membership(final[g][key],search,overlap) for g in G}
        filtered = []
        eligible_count = {}
        for g,h in (G,G[::-1]):
            picked = support_mask(xy(raw[g][key]),observed[g],xy(final[h][key]),anchor[h],detector["SUPPRESS"])
            filtered.extend(v for v,w in zip(raw[g][key],picked,strict=True) if w)
            eligible_count[g] = dict(final_in_both=int(anchor[g].sum()), final_exclusive=int((~anchor[g]).sum()),
                                     raw_in_both=int(observed[g].sum()),
                                     raw_in_both_supported=int((observed[g]&picked).sum()))
        double, branch = detector["dedup"](filtered)
        views[key] = dict(separate= inclusive, samepass_dedup=merged, overlap_confirmation=double)
        dist = cdist(xy(first),xy(second))
        shared = set(merged)&set(double)
        table[key] = dict(group_alarm_sum=len(inclusive),samepass_dedup=nms,overlap_confirmation=branch,
             by_group_overlap=eligible_count, group_alarm_pair_count_by_radius={
                 r:len(solve(dist,r,paired["assignment"])) for r in (240,500,1000)},
             joint_output_alarm_identity_changes=dict(same=len(shared),removed=len(set(merged)-shared),
                                                       added=len(set(double)-shared)))
    return views,table


def official(source, geometry, views, prior, search, paired, archive):
    geo,src,*_ = source[1]
    domains = {}
    for g in G:
        _,_,n,poly,grid,origin,_ = source[g]
        domains[g] = n,{cell:grid[cell] for cell in geometry[g]},origin,poly
    groups, receipt, _ = prior["refs"](geo,src,domains,archive)
    reference = {}
    for g, rows in groups.items():
        for key,start,middle,bracket,speed in rows:
            a,b,lo,hi = bracket
            pos = lo+(hi-lo)*(middle-a)/(b-a)
            e,n = search["WGS_LOCAL"].transform(*pos)
            reference.setdefault(key,[]).append((g,start,e,n,speed))
    keys = list(reference)
    moving = [i for i,key in enumerate(keys) if any(r[-1]>=prior["SPEED_KNOT"] for r in reference[key])]
    report = {}
    for arm, variants in views.items():
        distance = {}
        for method,calls in variants.items():
            array = np.full((len(keys),len(calls)),np.inf)
            for i,key in enumerate(keys):
                for g,s,e,n,speed in reference[key]:
                    for j,(_,gg,ss,_,_,x,y) in enumerate(calls):
                        if (gg,ss)==(g,s):
                            array[i,j]=min(array[i,j],np.hypot(e-x,n-y))
            distance[method]=array
        summary = {}
        for name, indices in (("all", list(range(len(keys)))),("moving_at_least_1_kn",moving)):
            sweep = {}
            for r in LIMITS:
                assignments = {m: solve(a[indices],r,paired["assignment"]) for m,a in distance.items()}
                old = assignments["separate"]
                comparisons = {}
                for method,hit in assignments.items():
                    target = variants[method]
                    common = old.keys()&hit.keys()
                    comparisons[method] = dict(matched=len(hit), unresolved_alarms=len(target)-len(hit),
                         original_reference_lost=len(old.keys()-hit.keys()), gained=len(hit.keys()-old.keys()),
                         references_retained_same_alarm=sum(variants["separate"][old[k]]==target[hit[k]] for k in common))
                sweep[r]=comparisons
            summary[name]=dict(qualified_unique=len(indices),radii=sweep)
        report[arm]=summary
    return dict(official_archive=receipt, duplicate_strict_ais_keys=receipt["repeated_keys"],
                all_arms=report, full_vessel_truth=False, private_positions_saved=False, formal_metrics=None)


def run(chart,archive,folder):
    search = runpy.run_path(str(G1/"study.py"))
    extension = runpy.run_path(str(G4/"study.py"))
    prior = runpy.run_path(str(search["EARLIER"]/"study.py"))
    detector = runpy.run_path(str(search["OLD"]))
    paired = runpy.run_path(str(BASE/"baltic_44a7_group1_paired_identity"/"study.py"))
    source, plans, geometry, overlap, plan_receipt = plan_sources(search,extension,prior,detector,chart)
    lock = save("lock.json",dict(protocol_sha256=sha(HERE/"PROTOCOL_ZH.md"),source_sha256=sha(Path(__file__)),
             published_exact_area_receipt=sha(EXACT),geometries=plan_receipt,overlap_cells=len(overlap),
             active_spatial_radius_m=detector["SUPPRESS"], actual_union_cells=len(geometry[1]|geometry[4]),
             before_ordinary_wave_or_AIS=True, formal_confirmation_scored=False),folder)
    print("Joint rules locked; replaying original waveforms",flush=True)
    raw,final,proof = {},{},{}
    for g in G:
        raw[g],final[g],proof[g]=receive(g,search,extension,detector,source[g],plans[g])
    views, counts = joint(raw,final,overlap,search,detector,paired)
    blind = save("alarms.json",dict(lock_sha256=lock,per_group=proof,summary=counts,before_AIS=True,
              positions_retained=False, output_sha256={key:{label:search["fingerprint"](arr)
              for label,arr in values.items()} for key,values in views.items()}),folder)
    print("Joint alarms sealed",counts,flush=True)
    findings = official(source,geometry,views,prior,search,paired,archive)
    save("ais.json",dict(alarms_sha256=blind,**findings),folder)
    print("Official references",findings["official_archive"],flush=True)


def main():
    import tempfile
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("verified_public_ocean",type=Path)
    parser.add_argument("official_ordinary_AIS_zip",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    files = ("lock.json","alarms.json","ais.json")
    if not args.verify:
        run(args.verified_public_ocean,args.official_ordinary_AIS_zip,HERE)
    else:
        with tempfile.TemporaryDirectory(prefix="baltic_44a7_joint_replay_",dir=HERE) as scratch:
            path = Path(scratch)
            run(args.verified_public_ocean,args.official_ordinary_AIS_zip,path)
            for item in files:
                assert (path/item).read_bytes() == (HERE/item).read_bytes()
        save("verification.json",dict(byte_exact={f:sha(HERE/f) for f in files},
                                     formal_confirmation_scored=False),HERE)


if __name__=="__main__":
    main()
