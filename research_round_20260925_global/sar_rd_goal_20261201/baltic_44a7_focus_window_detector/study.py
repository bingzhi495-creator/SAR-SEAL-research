"""Test measured 44A7 short-window timing without changing the detector threshold."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CROSS=runpy.run_path(str(ROOT/"baltic_44a7_cross_group_alarm_union"/"study.py"))
LINE=runpy.run_path(str(ROOT/"baltic_44a7_measured_focused_lineage"/"study.py"))
G4=ROOT/"baltic_44a7_group4_blind_transfer"
FILES=("lock.json","alarms.json","results.json")
STRATEGIES=("original","near","opposite")


def choose_window(times,old,target):
    chosen=min(times,key=lambda s:(abs(times[s]-target),s!=old,s))
    if chosen==old:
        return old,None
    delta=times[chosen]-times[old]
    opposite=[s for s in times if (times[s]-times[old])*delta<0]
    match=min(opposite,key=lambda s:(abs(times[s]-times[old]+delta),s)) if opposite else None
    return chosen,match


def focused_cells(geometry_path,kit_path):
    focus=runpy.run_path(str(LINE["FOCUS"]/"study.py"))
    kit=runpy.run_path(str(ROOT/"baltic_44a7_offline_blind_review"/"validate.py"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        products=pool.submit(LINE["product_metadata"],"103D",focus)
        official=pool.submit(kit["kit"],kit_path)
        parent,proof,parts=products.result()
        corp,fields=official.result()
    if not parent.endswith("_44A7.SAFE"):
        raise ValueError("Parent product is not exact")
    geometry=LINE["load"](geometry_path)
    times={}
    for tile in geometry["lattice_tiles"]:
        raw,count=fields["103D/"+tile["key"]]
        if not count:
            continue
        mask=np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder="little").astype(bool)
        loc,wet=focus["ground_points"](geometry,tile)
        points=loc[mask[wet.ravel()]]
        clocks=[]
        for g in parts.values():
            projected=g["geo"].points(points)
            included=LINE["is_iw3"](projected,g["bounds"])
            if not included.all():
                raise ValueError("The original common IW3 set changed")
            clocks.append(g["times"](projected))
        xy=np.column_stack(focus["TO_LONLAT"].transform(*points.T,direction="INVERSE"))
        cells=np.floor(xy / 250).astype(int)
        clock=np.column_stack(clocks)
        distinct,index=np.unique(cells,axis=0,return_inverse=True)
        for i,entry in enumerate(distinct):
            k=tuple(entry)
            if k in times:
                raise ValueError("Common projected pixels overlap across tiles")
            times[k]=clock[index==i]
    if sum(len(t) for t in times.values())!=1140711:
        raise ValueError("Previous measured common spatial count did not reproduce")
    return times,{"focus_manifest":proof,"offline_corpus_sha256":corp,"pol_receipts":{p:g["proof"] for p,g in parts.items()}}


def legal_windows(search,geo,native,prod,origin,plan,focus,speed):
    x, old, _, starts, _, _ = plan
    cell_set=set(old)&focus.keys()
    cells=np.asarray(sorted(cell_set),dtype=int).reshape(-1,2)
    if not len(cells):
        return {},{}
    legal={c:{} for c in cell_set}
    relaxed={c:{} for c in cell_set}
    q=native["q"]
    rank=q["rank"]*q["pri"]
    group_mid=native["t"][0]+(len(native["t"])-1)*q["pri"]/2
    passes={3:prod["minus_3dB"],6:prod["minus_6dB"]}
    sx=native["block_shape"][1]
    lo,hi=x*sx,min(native["cols"],(x+3)*sx)-native["chirp"]
    guard=search["GUARD"]
    corners=geo.xyz(*geo.inverse(
        cells[:,0,None]*250+np.array([0,0,250,250]),
        cells[:,1,None]*250+np.array([0,250,0,250])))
    beam_min,beam_max=prod["minus_6dB"]
    for start in starts:
        time=native["t"][start:start+64]
        w=dict(time=time,tx_time=time-rank,alternate_tx_time=time-rank-q["swst"],
               nominal_r0=origin,r0=geo.C/2*(rank+q["swst"]),
               range_axis=(native["dr"],(native["native_bins"]-2)*native["dr"]),center_timing=group_mid)
        available,_=geo.support(cells,250,w,prod,passes)
        middle=time[31]
        _,alpha=geo.two_way(prod["orbit"],corners,np.array([middle-rank]))
        relative=alpha[:,:,0]-prod["sweep"]*(middle-group_mid)
        midpoint_eligible=(relative.min(1)>=beam_min+.05)&(relative.max(1)<=beam_max-.05)
        fixed=available["beam6_all_offsets"] & {tuple(c) for c in cells[midpoint_eligible]}
        range_only=available["range_robust"]
        modeled=search["native_support"](geo,native,prod,{c:(0.,start) for c in range_only},origin,speed)
        for cell,value in modeled.items():
            bound=value[1]
            if bound[0]-guard<lo or bound[1]+guard>hi:
                continue
            relaxed[cell][start]=value
            if cell in fixed:
                legal[cell][start]=value
    for c in cell_set:
        s,_=old[c]
        if legal[c].get(s)!=old[c]:
            raise ValueError("Original same-cell windows fail to recover in extended search")
    return legal,relaxed


def comparisons(native,plans,times):
    mids={s:float((native["t"][s]+native["t"][s+63])/2) for s in native["starts"]}
    execution={}
    coverage={}
    for mode,collections in plans.items():
        arms={name:{} for name in STRATEGIES}
        arm_pairs={name:{} for name in STRATEGIES}
        role=Counter()
        timing={}
        for x,original,legal in collections:
            primary={name:{} for name in STRATEGIES}
            matched={name:{} for name in STRATEGIES}
            for cell,options in legal.items():
                old=original[cell][0]
                close,opposite=choose_window({s:mids[s] for s in options},old,float(times[cell].mean()))
                role["all_cells"]+=1
                role["multiple_eligible_windows"]+=len(options)>1
                role["retimed"]+=close!=old
                role["retimed_has_opposite"]+=close!=old and opposite is not None
                role["retimed_no_opposite"]+=close!=old and opposite is None
                for key,s in zip(STRATEGIES,(old,close,opposite),strict=True):
                    if s is None:
                        continue
                    view=timing.setdefault(key,Counter())
                    pixels=times[cell]
                    first,last=native["t"][s],native["t"][s+63]
                    view["cells"]+=1
                    view["pixels"]+=len(pixels)
                    view["both_zero_Doppler_in_receive"]+=int(((pixels>=first)&(pixels<=last)).all(1).sum())
                    view["both_within_100ms_midpoint"]+=int((abs(pixels-mids[s])<=.100).all(1).sum())
                    primary[key][cell]=options[s]
                    if opposite is not None:
                        matched[key][cell]=options[s]
            for key in STRATEGIES:
                arms[key][x]=primary[key]
                arm_pairs[key][x]=matched[key]
        execution[mode]=(arms,arm_pairs)
        coverage[mode]={"reassignment":dict(role),"time_intersections":{k:dict(a) for k,a in timing.items()}}
    return execution,coverage


def filtered_scans(search,nor,native,domains,cache):
    candidates={name:[] for name in CROSS["BRANCHES"]}
    windows=0
    for x,domain in domains.items():
        for start in sorted({item[0] for item in domain.values()}):
            original,gated,_=search["row_values"](nor,x,start,cache[x,start],domain,native)
            candidates["original"].extend(original)
            candidates["matched_gate"].extend(gated)
            windows+=1
    return candidates,{name:nor["dedup"](v)[0] for name,v in candidates.items()},windows


def get_reference(geo,src,native,poly,origin,domain,prior,archive):
    converted={c:(0.,s) for plan in domain.values() for c,(s,_) in plan.items()}
    rows,receipt,_=prior["refs"](geo,src,{4:(native,converted,origin,poly)},archive)
    return {r[0]:list(r[1:]) for r in rows[4]},receipt


def refs_assess(search,pair,candidates,all_refs):
    output={}
    common=set.intersection(*(set(x) for x in all_refs.values()))
    for start,sources in all_refs.items():
        keys=sorted(common)
        details={}
        for arm,calls in candidates[start].items():
            rows=np.full((len(keys),len(calls)),np.inf)
            for i,key in enumerate(keys):
                step,middle,bracket,speed=sources[key]
                a,b,left,right=bracket
                pos=left+(right-left)*(middle-a)/(b-a)
                e,n=search["WGS_LOCAL"].transform(*pos)
                for j,row in enumerate(calls):
                    if row[2]==step:
                        rows[i,j]=np.hypot(e-row[5],n-row[6])
            details[arm]={r:len(CROSS["solve"](rows,r,pair["assignment"])) for r in search["RADII"]}
        output[start]=details
    return {"common_strict_AIS_references":len(common),"per_arm_eligible":[len(v) for v in all_refs.values()],
            "same_original_grid_representative_match":output}


def run(chart, geometry, kit, archive, target):
    search=runpy.run_path(str(CROSS["G1"]/"study.py"))
    extension=runpy.run_path(str(G4/"study.py"))
    nor=runpy.run_path(str(search["OLD"]))
    prior=runpy.run_path(str(search["EARLIER"]/"study.py"))
    pair=runpy.run_path(str(ROOT/"baltic_44a7_group1_paired_identity"/"study.py"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        focus=pool.submit(focused_cells,geometry,kit)
        setup=pool.submit(extension["admission"],search,prior,chart)
        times,focus_proof=focus.result()
        geo,src,native,prod,poly,original,origin,sizes,*_=setup.result()
    eligible=search["native_support"](geo,native,prod,original,origin,nor["LOS_SPEED"])
    original_plans,_=extension["choose"](search,native,eligible,sizes)
    strict=[]
    relaxed=[]
    old_lock=CROSS["read"](G4/"prelock.json")
    for plan in original_plans:
        x,old,*_=plan
        if search["fingerprint"](sorted(old.items()))!=old_lock["registered_stripes"][str(x)]["geometry_and_native_window_sha256"]:
            raise ValueError("Original source geometry changed")
        faithful,range_only=legal_windows(search,geo,native,prod,origin,plan,times,nor["LOS_SPEED"])
        strict.append((x,old,faithful))
        relaxed.append((x,old,range_only))
    options,coverage=comparisons(native,{"strict_original_conditions":strict,"range_only_diagnostic":relaxed},times)
    lock=CROSS["save"]("lock.json",{"code":CROSS["sha"](Path(__file__)),"protocol":CROSS["sha"](HERE/"PROTOCOL_ZH.md"),
       "parent_geometry":CROSS["sha"](G4/"prelock.json"),"focus_proof":focus_proof,"scope":coverage,"sealed_before_echo_and_AIS":True,
       "formal_confirmation_scored":False},target)
    print("Sealed exact geometry",coverage,flush=True)
    patch_scope=search["row_values"].__globals__
    with patch.dict(patch_scope,G=4),ThreadPoolExecutor(max_workers=7) as pool:
        jobs={(x,s):pool.submit(search["read_row"],src,native,s,x,sizes)
              for x,_,_,starts,_,_ in original_plans for s in starts}
        cache={}
        full_receipts=[]
        for key,job in jobs.items():
            data,receipts,_=job.result()
            cache[key]=data
            full_receipts.extend(receipts)
        older=CROSS["read"](G4/"blind.json")
        original_domains={x:domain for x,domain,*_ in original_plans}
        _,base,_=filtered_scans(search,nor,native,original_domains,cache)
        old_objects=[item for q in older["stripe_measurement"].values() for item in q["objects"]]
        if (search["fingerprint"]((base["original"],base["matched_gate"]))!=older["joint_alarm_digest"]
              or sorted(full_receipts)!=[tuple(v) for v in sorted(old_objects)]):
            raise ValueError("Exact old full-scan alarms or public objects changed")
        final={}
        armed={}
        paired_armed={}
        for mode,(arms,matches) in options.items():
            candidates={}
            paired_candidates={}
            score={}
            for key in STRATEGIES:
                domain=matches[key] if key=="opposite" else arms[key]
                _,calls,_=filtered_scans(search,nor,native,domain,cache)
                _,paired_calls,_=filtered_scans(search,nor,native,matches[key],cache)
                score[key]={"all_alarms":{n:len(v) for n,v in calls.items()},
                            "equal_control_support_alarms":{n:len(v) for n,v in paired_calls.items()},
                            "all_alerts_sha256":search["fingerprint"](calls)}
                candidates[key]=calls
                paired_candidates[key]=paired_calls
            final[mode]=score
            armed[mode]=candidates
            paired_armed[mode]=paired_candidates
    before=CROSS["save"]("alarms.json",{"lock_sha256":lock,"per_mode":final,
                 "echo_bytes":sum(v[2] for v in full_receipts),"exact_original_all_alarms":True,"before_AIS":True},target)
    # AIS streams use the already-published ordinary archive. Scope builder is
    # called once per distinct choice, so equivalent window plans are reused.
    memo={}
    reference={}
    for mode,(arms,matches) in options.items():
        scopes=(("all_shared_cells",arms,armed[mode],("original","near")),
                ("opposite_control_cells",matches,paired_armed[mode],STRATEGIES))
        reference[mode]={}
        for label,domains,calls,keys in scopes:
            reports={}
            receipts={}
            for key in keys:
                plans=domains[key]
                stamp=search["fingerprint"](sorted((tuple(map(int,c)),int(v[0])) for domain in plans.values() for c,v in domain.items()))
                if stamp not in memo:
                    memo[stamp]=get_reference(geo,src,native,poly,origin,plans,prior,archive)
                reports[key],receipts[key]=memo[stamp]
            score=refs_assess(search,pair,{k:calls[k] for k in keys},reports)
            reference[mode][label]={"score":score,"official_source_receipts":receipts}
    CROSS["save"]("results.json",{"alarms_sha256":before,"official_association":reference,
                  "formal_confirmation_scored":False,"sparse_reference_is_not_census":True},target)
    print("Original native alarms verified and 103D matched-water detector replay complete",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for q in ("chart","geometry","kit","ais"):
        parser.add_argument(q,type=Path)
    parser.add_argument("--verify",action="store_true")
    o=parser.parse_args()
    if o.verify:
        with TemporaryDirectory() as tmp:
            new=Path(tmp)
            run(o.chart,o.geometry,o.kit,o.ais,new)
            for name in FILES:
                if (new/name).read_bytes()!=(HERE/name).read_bytes():
                    raise ValueError(f"Independent replay changed {name}")
        print("All locked summaries reproduced byte for byte.")
    else:
        run(o.chart,o.geometry,o.kit,o.ais,HERE)
