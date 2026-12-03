"""Measure fixed West alarms under early same- and opposite-direction VH observations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "west_grd_polar_contrast"), str(PUBLIC / "west_background_feature_audit"), str(PUBLIC)]
from extract_polar import ORIGINAL_HIGH, read_calls, sampler, sampling_offsets
from study_edge import LATE, SCOPES, audit, scene_for, two_dates
from west_prejuly_persistent_sites.site_features import layout, local_max
from west_budget_recovery.replay import snapshot
from west_background_feature_audit.evaluate_coast import pair_up
from focused_teacher_hard_pairs.study import exclusive

CAP=112 << 20
CUT="20200719"
VIEWS=("current","down1","down2")
NAMES=("same","same_rotated","opposite","opposite_rotated","cross","cross_rotated")
EXTRA=("explicit_nonship","unmatched")


def js(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")


def rows_for(data, project, day):
    groups = {s: read_calls(data,project,day,s) for s in SCOPES}
    _, zone, origin = groups["full"]
    high = []
    for calls,z,o in groups.values():
        if z != zone or not np.array_equal(o,origin):
            raise ValueError("The two scopes require the same ground grid")
        high.append(calls[calls[:,0]>=ORIGINAL_HIGH,1:])
    keys = np.unique(np.concatenate(high),axis=0)
    center = origin + 20 * np.column_stack((keys[:,1] + .5, -keys[:,0] - .5))
    offsets = sampling_offsets()
    return groups, keys, center[:,None] + offsets, zone


def metadata_for_down(day):
    current = js(PUBLIC/"west_grd_novelty/sources.json")[day]
    source = js(PUBLIC/"west_prejuly_persistent_sites/history_sources.json")[day]
    chosen = source["history"][-2:]
    if len(chosen)!=2 or not chosen[0]["date"] < chosen[1]["date"] < CUT:
        raise ValueError("Requires two distinct strictly earlier observation dates")
    return [current["groups"][2],*(d["assets"] for d in chosen)]


def mosaic(assets, archive, zone, points):
    signal = np.full(points.shape[:-1],np.nan,np.float32)
    receipts=[]
    for asset in assets:
        pending=~np.isfinite(signal)
        if not pending.any():
            break
        samples, receipt = sampler(asset, archive, zone, points[pending], "VH", CAP)
        signal[pending]=samples
        receipts.append(receipt)
    return signal,receipts


def base(data,project,scratch,day):
    _, keys, points, zone = rows_for(data,project,day)
    groups=metadata_for_down(day)
    with ThreadPoolExecutor(max_workers=3) as executor:
        work=[executor.submit(mosaic,assets,scratch/"in_memory_tiles", zone, points) for assets in groups]
        results=[job.result() for job in work]
    save(scratch/f"{day}_base_receipt.json",
         {"day":day,"measurement":dict(zip(VIEWS,[r for _,r in results],strict=True)),
          "samples":{k:int(np.isfinite(image).sum()) for k,(image,_) in zip(VIEWS,results,strict=True)}})
    np.savez_compressed(scratch/f"{day}_base.npz",keys=keys,profiles=np.stack([v for v,_ in results]))


def opposite(data, project, scratch, archive):
    from sampling import plan, measure as read_plan

    sources=js(PUBLIC/"west_opposite_track_assets/assets.json")
    cases=sources["cases"]
    outputs={day: rows_for(data,project,day)[1:] for day in LATE}
    if any(zone!=31 for _,_,zone in outputs.values()):
        raise ValueError("Shared orbit reuse requires a common UTM zone")
    shared=set.intersection(*(set(map(int,cases[day]["selected_relative_orbits"])) for day in LATE))
    if len(shared)!=1:
        raise ValueError("Expected a single eligible shared ascending track")
    first=shared.pop()
    receipt={"main_relative_orbit":first,"passes":[],"per_day":{}}

    def read_orbit(day,track,points,last=False):
        groups=[g for g in cases[day]["groups"] if int(g["relative_orbit"])==track]
        groups.sort(key=lambda item:item["date"])
        if len(groups)!=2 or not groups[0]["date"] < groups[1]["date"] < CUT:
            raise ValueError("Each track requires two registered, strictly earlier dates")
        out=[]
        for visit in groups:
            p=plan([sources["assets"][key] for key in visit["products"]],archive,31,points,
                   per_asset_cap=192<<20,total_cap=448<<20)
            summary=p.report(full_intervals=False)
            if not p.fits:
                save(scratch/"failed_range_plan.json",summary)
                raise RuntimeError("Historical data required more bytes than the registered range budget")
            img, note=read_plan(p)
            receipt["passes"].append({"day":day,"track":track,"date":visit["date"],
                                      "fallback":last,"plan":summary,"reading":note})
            print("measured",day,track,visit["date"],"finite samples",int(np.isfinite(img).sum()),flush=True)
            out.append(img)
        return np.stack(out)

    combined=np.concatenate([outputs[d][1] for d in LATE])
    pair=read_orbit(LATE[0],first,combined)
    start=0
    for day in LATE:
        keys,points,_ = outputs[day]
        stop=start+len(keys)
        primary=pair[:,start:stop].copy()
        wanted=~opposite_coverage(primary)
        source_ready=int((~wanted).sum())
        if wanted.any():
            fallback_tracks=[t for t in cases[day]["selected_relative_orbits"] if int(t)!=first]
            if len(fallback_tracks)!=1:
                raise ValueError("Expected the one preselected fallback relative orbit")
            alternative=read_orbit(day,int(fallback_tracks[0]),points[wanted],last=True)
            improve=opposite_coverage(alternative)
            primary[:,np.flatnonzero(wanted)[improve]]=alternative[:,improve]
        final=int(opposite_coverage(primary).sum())
        receipt["per_day"][day]={"original_and_isolated_candidates":len(keys),"primary_complete":source_ready,
                                 "fallback_complete":final-source_ready,"complete":final}
        np.savez_compressed(scratch/f"{day}_opposite.npz",keys=keys,profiles=primary)
        start=stop
    save(scratch/"opposite_receipt.json",receipt)


def measure(profiles, offsets=None):
    offsets=sampling_offsets() if offsets is None else offsets
    disk,ring,xy,rotations,lookup=layout(offsets)
    usable=np.isfinite(profiles).all(axis=0)
    obs=usable[:,disk]
    common=obs & obs[:,rotations[2]]
    background=usable[:,ring]
    ready=(common.mean(axis=1)>=.90)&(background.mean(axis=1)>=.90)&common[:,0]
    values = {arm:np.full((len(ready),3),np.nan) for arm in NAMES}
    if not ready.any():
        return ready,values
    ring_center=np.nanmedian(np.where(background[ready][None],profiles[:,ready][:,:,ring],np.nan),axis=2)
    grid=np.where(common[ready][None],profiles[:,ready][:,:,disk]-ring_center[:,:,None],-np.inf)
    peaks=[local_max(view,lookup) for view in grid]
    rotated={j:local_max(grid[j][:,rotations[2]],lookup) for j in (2,4)}
    row=np.arange(len(peaks[0]))
    for kind, initial in (("same",[1]),("opposite",[3]),("cross",[1,3])):
        discover=np.minimum.reduce([peaks[i] for i in initial])
        anchor=np.where(common[ready],discover,-np.inf).argmax(axis=1)
        cur=peaks[0][row,anchor]
        movement=np.linalg.norm(xy[anchor],axis=1)*2
        confirm=[i+1 for i in initial]
        for arm,v in ((kind,peaks),(kind+"_rotated",rotated)):
            confidence=np.minimum(discover[row,anchor],np.minimum.reduce([v[i][row,anchor] for i in confirm]))
            gate=np.clip(1-(peaks[0].max(axis=1)-cur)/6,0,1)
            values[arm][ready]=np.column_stack([confidence,gate,movement])
    return ready,values


def opposite_coverage(profiles):
    disk,ring,*_=layout(sampling_offsets())
    usable=np.isfinite(profiles).all(axis=0)
    return (usable[:,disk].mean(axis=1)>=.90)&(usable[:,ring].mean(axis=1)>=.90)&usable[:,disk[0]]


def match_diagnostics(calls, events, origin, values, ready, score_arm):
    present=np.flatnonzero(ready)
    if not len(present):
        return {"pairs":0}
    relative,positive=exclusive(calls[present],events,origin)
    use=present[relative]
    if not len(use):
        return {"pairs":0}
    controls=np.column_stack([calls[use,0],values["same"][use,0]])
    pairs=pair_up(np.where(positive,2,1),np.zeros(len(use)),controls,np.array([.25,2.]))
    if not len(pairs):
        return {"pairs":0}
    p,n=use[pairs[:,0]],use[pairs[:,1]]
    delta=values[score_arm][n,0]*values[score_arm][n,1] - values[score_arm][p,0]*values[score_arm][p,1]
    return {"pairs":len(delta), "consistent_more_nonship":int((delta>1.e-7).sum()),
            "equal":int((abs(delta)<=1.e-7).sum()),"median_db_weighted_gap":round(float(np.median(delta)),5)}


def roles_for(marks, elig, yes):
    output={}
    for _,label,_,i in marks:
        k=output.setdefault(label,Counter(total=0,matched_support=0,strong=0))
        k["total"]+=1
        if elig[i]:
            k["matched_support"]+=1
            if yes[i]:
                k["strong"]+=1
    return {k:dict(v) for k,v in output.items()}


def subset(values, keys, calls, blank_shape=()):
    m = {tuple(x):j for j,x in enumerate(keys)}
    arr = np.full((len(calls),*blank_shape),np.nan)
    rows=[(i,m[tuple(rc)]) for i,(_, *rc) in enumerate(calls) if tuple(rc) in m]
    if rows:
        i,j=np.asarray(rows,dtype=int).T
        arr[i]=values[j]
    return arr


def summarize(data,project,scratch,outfile,union=False):
    baselines={"raw":136,"catalogue":135}
    reports={}
    for scope,(area,n) in SCOPES.items():
        all_days={}
        for day in LATE:
            groups,keys,_,_=rows_for(data,project,day)
            calls,_,origin=groups[scope]
            with np.load(scratch/f"{day}_base.npz",allow_pickle=False) as f:
                np.testing.assert_array_equal(f["keys"],keys)
                fixed=f["profiles"]
            with np.load(scratch/f"{day}_opposite.npz",allow_pickle=False) as f:
                np.testing.assert_array_equal(f["keys"],keys)
                opposite=f["profiles"]
            visible=opposite_coverage(np.concatenate((fixed[:1],opposite)))
            ready,features=measure(np.concatenate((fixed,opposite)))
            values={kind:subset(v,keys,calls,(3,)) for kind,v in features.items()}
            available=np.isfinite(values["same"][:,0])
            opposite_available=np.nan_to_num(subset(visible,keys,calls),nan=0.)>0
            scene=scene_for(calls,audit.references(project,data,day,origin)[scope],origin)
            original_high=calls[:,0]>=ORIGINAL_HIGH
            all_days[day]=(calls,scene,origin,original_high,two_dates(project,scene.positions),available,opposite_available,values)
        group={"area_km2":area,"reference_ships":n,"extra_budget":int(area//1000)}
        for arm in baselines:
            controls=(*NAMES,"same_or_opposite","same_or_rotated_opposite") if union else NAMES
            observed={}; scenes={}; inventories={}; altered={k:{} for k in controls}
            vetoes={k:{} for k in controls}
            for day,(calls,scene,origin,high,listed,ready,visible,values) in all_days.items():
                mask=high & (~listed if arm=="catalogue" else True)
                marks=scene.mark(calls[mask])
                observed[day]=marks
                scenes[day]=scene
                signals={}
                intermediate={}
                for name,v in values.items():
                    active=ready & (v[:,0]>=8.) & (v[:,1]>0.)
                    penalty=np.nan_to_num(np.clip((v[:,0]-8.)/8.,0.,1.)*v[:,1],nan=0.)
                    intermediate[name]=(active,penalty,v[:,2])
                if union:
                    x=intermediate["same"]
                    for name, opposite_view in (("same_or_opposite","opposite"),
                                                ("same_or_rotated_opposite","opposite_rotated")):
                        y=intermediate[opposite_view]
                        intermediate[name]=(x[0] | y[0],np.maximum(x[1],y[1]),y[2])
                for name,(active,penalty,separation) in intermediate.items():
                    new=calls.copy()
                    new[:,0]-=penalty
                    altered[name][day]=scene.mark(new[mask & (new[:,0]>=ORIGINAL_HIGH)])
                    vetoes[name][day]=scene.mark(calls[mask & ~active])
                    roles=roles_for(marks,ready,active)
                    diagnostic_floor=sum(roles.get(k,{}).get("total",0)-roles.get(k,{}).get("strong",0)
                                         for k in EXTRA)
                    signals[name]={"by_role":roles,"outside_strong_extra_lower_bound":diagnostic_floor,
                                   "disjoint_rotated":int(np.sum(mask & ready & (separation>80.)))}
                inv=roles_for(marks,visible,visible)
                bound=sum(inv.get(k,{}).get("total",0)-inv.get(k,{}).get("matched_support",0) for k in EXTRA)
                inventories[day]={"opposite_coverage":inv, "same_and_opposite":signals,
                                 "unaffected_benchmark_extra_lower_bound": bound,
                                 "pairs_opposite":match_diagnostics(calls,scene.events,origin,values,ready&mask,"opposite"),
                                 "pairs_opposite_rotation":match_diagnostics(calls,scene.events,origin,values,ready&mask,"opposite_rotated")}
            before=snapshot(observed,scenes,ORIGINAL_HIGH)[0]
            if scope=="full":
                assert before["tp"]==baselines[arm] and before["fp"]=={"raw":631,"catalogue":479}[arm]
            group[arm]={"by_day":inventories,"baseline":before,
                        "bounded_linear_probe":{k:snapshot(v,scenes,ORIGINAL_HIGH)[0] for k,v in altered.items()},
                        "hard_diagnostic_veto":{k:snapshot(v,scenes,ORIGINAL_HIGH)[0] for k,v in vetoes.items()},
                        "unaffected_benchmark_extra_lower_bound":sum(row["unaffected_benchmark_extra_lower_bound"] for row in inventories.values()),
                        "strong_evidence_only_extra_lower_bound": {
                            k:sum(row["same_and_opposite"][k]["outside_strong_extra_lower_bound"]
                                  for row in inventories.values()) for k in controls}}
        reports[scope]=group
    output={"original_cut":ORIGINAL_HIGH,"day_scope":LATE,
            "formal_confirmation_scored":False,"plans":reports}
    if union:
        output["union_control_added_after_primary_development_result"]=True
    save(outfile,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("base","opposite","score"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("scratch",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"results.json")
    p.add_argument("--day",choices=LATE)
    p.add_argument("--public-archive",type=Path)
    p.add_argument("--union-followup",action="store_true")
    a=p.parse_args()
    a.scratch.mkdir(parents=True,exist_ok=True)
    if a.phase=="base":
        for day in [a.day] if a.day else LATE:
            base(a.data,a.project,a.scratch,day)
    elif a.phase=="opposite":
        opposite(a.data,a.project,a.scratch,a.public_archive or a.scratch/"in_memory_tiles")
    else:
        summarize(a.data,a.project,a.scratch,a.output,a.union_followup)


if __name__=="__main__":
    main()
