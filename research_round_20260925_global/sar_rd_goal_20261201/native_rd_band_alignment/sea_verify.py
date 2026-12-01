"""Independent area, source-band score, monotone threshold, and one-to-one sea-role checks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import os
import sys
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DAYS = ("20200719","20200724","20200824","20200910")
ARMS = ("source","matched_moments","coral","paired","wrong_chart","reflected_fit","target")
spec = importlib.util.spec_from_file_location("prior_independent_band_verification",
                                              HERE.parent/"native_rd_candidate_band/verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def read_json(p):
    return json.loads(p.read_bytes())


def extract(x, params):
    for k in (0,3,6):
        x = audit.conv(x,params[f"layers.{k}.weight"],params[f"layers.{k}.bias"])
        if k != 6:
            c,h,w=x.shape
            x=x.reshape(c,h//2,2,w//2,2).mean(axis=(2,4))
    assert x.shape==(24,16,16)
    return np.array([np.r_[block.mean(axis=(1,2)),block.max(axis=(1,2))]
                     for j in range(13) for block in [x[:,:,j:j+4]]])


def probe_chart_scores(project,day,ids,valid,chart,weights,states):
    # Fixed systematic sample, file data in full native VH and an implementation independent of Torch.
    selected=np.flatnonzero(valid)
    selected=selected[np.linspace(0,len(selected)-1,3,dtype=int)]
    paths={int(p.name.split("-VD_")[1].split("_")[0]):p for p in
           (audit.source(project,day)/"native").glob("*-vh-*-VD_*_rescaled.npy")}
    worst={a:0. for a in ARMS}
    for i in selected:
        raw=np.load(paths[ids[i]],mmap_mode="r",allow_pickle=False)
        assert raw.dtype==np.complex64 and raw.shape[1]==512
        feature_input=audit.signal(raw)[None,:,:]
        estimates=defaultdict(list)
        for pars,state in zip(weights,states):
            f=extract(feature_input,pars)
            zs=(f-state["mu_s"])/state["sd_s"]
            zr=(f-state["mu_r"])/state["sd_r"]
            for a in ARMS:
                if a=="source": vec=zs
                elif a=="target": vec=zr
                else: vec=zr@state[a]
                prefix="target" if a=="target" else "source"
                estimates[a].append(expit(vec@state[prefix+"_w"]+state[prefix+"_b"]))
        for a,three in estimates.items():
            calc=np.clip(np.mean(three,axis=0),1e-12,1-1e-12)
            worst[a]=max(worst[a],float(np.max(abs(calc-expit(chart[a][i])))))
    assert max(worst.values())<2e-5,worst
    return dict(actual_native_charts=len(selected),bands_per_chart=13,output_arms=7,
                maximum_probability_error=worst,total_valid_charts=int(np.sum(valid)))


def area_cells(data,day,scope,old):
    if scope=="sub":
        with np.load(data/"multidate_dense_control"/f"{day}_domain.npz") as z:
            return sum(np.count_nonzero(z[f]) for f in z.files)
    folder=data/"dense_polar_channels"/day
    total=0
    for filename in read_json(folder/"grid.json")["files"]:
        with np.load(folder/filename) as z:
            r0,c0=z["offset"]
            sr,sc,h,w=z["core"]
            r,c=r0+sr,c0+sc
            if scope=="cal" and old.split(day,r,c)!="cal":
                continue
            mask=z["domain"][sr:sr+h,sc:sc+w]
            if scope=="cal":
                rix,cix=np.ogrid[r:r+h,c:c+w]
                mask=mask & old.adapt.inside(rix,cix)
            total+=np.count_nonzero(mask)
    return int(total)


def scores(day,calls,owner,col,chart,valid):
    good=owner>=0
    assert np.array_equal(np.isfinite(col),good) and valid[owner[good]].all()
    owners=owner[good]
    # Resolve closest physical band center independently, using the larger start in an exact tie.
    left=audit.closest_start(col[good],4)
    groups=[np.flatnonzero(owners==idx) for idx in np.unique(owners)]
    perm=np.arange(len(left))
    rand=np.random.Generator(np.random.PCG64(int(day)+14531))
    for group in groups:
        perm[group]=rand.permutation(group)
    assert np.array_equal(np.sort(perm),np.arange(len(perm))) and np.array_equal(owners,owners[perm])
    emitted={"base":calls[:,0].astype("float64")}
    differences={"base":np.zeros(len(calls))}
    changed={}
    for a in ARMS:
        table=chart[a]
        good_table=table[valid]
        assert np.isfinite(good_table).all() and np.isnan(table[~valid]).all()
        # Subtract the same chart's full 13-band mean; rows with no chart get exactly zero correction.
        centered=good_table-good_table.mean(1,keepdims=True)
        assert np.max(abs(centered.sum(1)))<1e-10
        to_valid=np.full(len(valid),-1,dtype="int32")
        to_valid[valid]=np.arange(valid.sum())
        adjustment=centered[to_valid[owners],left]
        moved=adjustment[perm]
        for group in groups:
            assert np.array_equal(np.sort(adjustment[group]),np.sort(moved[group]))
        for label,vals in ((a,adjustment),(a+"_shuffled",moved)):
            delta=np.zeros(len(calls))
            delta[good]=vals
            differences[label]=delta
            final=emitted["base"]+delta
            assert np.array_equal(final[~good],emitted["base"][~good])
            emitted[label]=final
        changed[a]=int(np.sum(moved!=adjustment))
    return emitted,differences,dict(candidates=len(good),has_chart=int(good.sum()),fallback=int((~good).sum()),
            distinct_charts_with_candidates=len(groups),chart_histograms_verified=7*len(groups),
            event_rows_permuted=int(np.sum(perm!=np.arange(len(perm)))),
            nominal_bands_changed=int(np.sum(left[perm]!=left)),values_moved=changed)


def target_curve(banks,n,area,report):
    s,k=[np.concatenate(v) for v in zip(*banks)]
    order=np.argsort(-s,kind="stable")
    ends=np.flatnonzero(np.r_[s[order][1:]!=s[order][:-1],True])
    k=k[order]
    hits=np.cumsum(k==0)[ends]
    extra=np.cumsum((k>=1)&(k<=3))[ends]
    budget=int(np.floor(area/1000))
    strict=(10*hits>=9*(hits+extra)) & (extra<=budget) & (hits>0)
    rank=report["ranking"]
    assert rank["max_tp_at_area_budget"]==int(hits[extra<=budget].max(initial=0))
    assert rank["maximum_possible_hits_at_all_emitted_calls"]==int(hits[-1])
    assert rank["candidates"]==len(s) and bool(rank["any_joint_p90_r80_d1"])==bool(np.any(strict & (5*hits>=4*n)))
    assert np.isclose(rank["largest_recall_at_precision90_density1"],hits[strict].max(initial=0)/n,rtol=0,atol=1e-12)
    for entry in report["locked"].values():
        if entry is None:continue
        tp,fp=entry["tp"],entry["fp"]
        assert entry["fn"]==n-tp and abs(entry["fp_per_1000_km2"]-1000*fp/area)<1e-8
        assert abs(entry["recall"]-tp/n)<1e-12
        assert bool(entry["p90_r80_d1"])==bool(10*tp>=9*(tp+fp) and 5*tp>=4*n and fp<=budget)


def run(project,data):
    import torch
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    old.prior.scan.geolibs()
    from assess import reference_sets
    impl_spec=importlib.util.spec_from_file_location("production_alignment_sea",HERE/"sea.py")
    production=importlib.util.module_from_spec(impl_spec)
    impl_spec.loader.exec_module(production)
    sys.path.insert(0,str(project))
    july=read_json(HERE/"thresholds.json");late=read_json(HERE/"results.json")
    digest=hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()
    assert late["locked_sha256"]==digest and late["formal_confirmation_scored"] is False
    prior=read_json(HERE.parent/"weak_background_chart_rerank/thresholds.json")
    prior_late=read_json(HERE.parent/"weak_background_chart_rerank/results.json")
    assert july["locks"]["base"]==prior["locks"]["base"]
    weights=[];states=[]
    for seed in (23,47,89):
        state=torch.load(data/"native_rd_empty_training"/f"empty_{seed}.pt",map_location="cpu",weights_only=True)
        weights.append({k:v.numpy().astype("f8") for k,v in state.items()})
        with np.load(data/HERE.name/f"seed_{seed}.npz") as z:
            states.append({k:z[k] for k in z.files})
    stage_area=defaultdict(float);stage_ships=Counter()
    pooled=defaultdict(lambda:defaultdict(list))
    verified={};geometry={};native={}
    daily_count=pooled_count=0
    for d in DAYS:
        early=d in DAYS[:2]
        if early:
            _,entries,aff,inv=old.adapt.read_truth(d,data)
            valid_rows=old.retained(entries,data/"dense_polar_channels"/d)
            refs=[(k,p) for k,p,r,c in valid_rows if old.split(d,r,c)=="cal" and old.adapt.inside(r,c)]
            scopes={"cal":(refs,None)}
        else:
            original,aff,inv=reference_sets(d,data)
            scopes={"full":original["full_supported"],"sub":original["external_supported"]}
        with np.load(data/"native_rd_candidate_band"/f"{d}_bands.npz") as z:
            # Geometry verification requires chart ids and validity only.
            geo={k:z[k] for k in ("ids","valid")}
        with np.load(data/HERE.name/f"{d}_scores.npz") as z:
            assert set(z.files)==set(ARMS)
            chart={k:z[k] for k in z.files}
        native[d]=probe_chart_scores(project,d,geo["ids"],geo["valid"],chart,weights,states)
        for scope,(refs,declared) in scopes.items():
            stem=f"{d}_{scope}"
            cells=area_cells(data,d,scope,old)
            area=cells*.0004
            if declared is not None:assert np.isclose(area,declared,rtol=0,atol=1e-8)
            calls,owner,col,coords,geometry[stem]=audit.associations(project,data,d,scope,geo,aff,inv)
            if scope=="sub":
                path,field=data/"dense_identity_heads"/f"{d}_sub_calls.npz","ordinary"
            else:
                path,field=data/"dense_polar_channels"/f"{d}_calls.npz","aligned"
            with np.load(path) as z:assert np.array_equal(calls,z[field])
            s,delta,verified[stem]=scores(d,calls,owner,col,chart,geo["valid"])
            recorded_calls,recorded_owner,recorded_scores=production.read_scores(data,d,scope)
            assert np.array_equal(calls,recorded_calls) and np.array_equal(owner,recorded_owner)
            assert set(recorded_scores)==set(s) and all(np.array_equal(a,recorded_scores[k]) for k,a in s.items())
            near,roles=audit.neighbors(coords,refs)
            n=roles.count("ship")
            stage_area[scope]+=area;stage_ships[scope]+=n
            report=(july if early else late)["daily"][stem]
            assert n==report["ships"] and np.isclose(area,report["area_km2"],rtol=0,atol=1e-8)
            base_kind=audit.mark(s["base"],near,roles)
            use=s["base"]>=prior["locks"]["base"]["cal_recall80"]
            fixed={}
            for a,values in s.items():
                kinds=base_kind if a=="base" else audit.mark(values,near,roles)
                bank=(values,kinds)
                pooled[scope][a].append(bank)
                if not early:
                    recorded=report["models"][a]
                    audit.curve([bank],n,area,recorded,july["locks"][a])
                    target_curve([bank],n,area,recorded)
                    daily_count+=1
                    diag=audit.chart_pairs(base_kind,use,owner,delta[a])
                    if diag["pairs"]:fixed[a]=diag
            if not early:assert fixed==late["within_chart_diagnostics"][stem]
            verified[stem].update(ships=n,cells=cells,area_km2=area)
    checks={}
    for scope,arms in pooled.items():
        early=scope=="cal";first=july if early else late
        info=first["pooled"][scope];n=stage_ships[scope];area=stage_area[scope]
        assert n==info["ships"] and np.isclose(area,info["area_km2"],rtol=0,atol=1e-8)
        assert info["budget"]==int(area//1000)
        for a,rows in arms.items():
            rec=info["models"][a]
            audit.curve(rows,n,area,rec,july["locks"][a],cal=early)
            target_curve(rows,n,area,rec);pooled_count+=1
        assert info["models"]["base"]==(prior if early else prior_late)["pooled"][scope]["models"]["base"]
        def at80(a):
            return info["models"][a]["ranking"]["first_group_at_recall80"]["fp"]
        if not early:
            test=all(at80("paired")<at80(c) for c in ("base","wrong_chart","paired_shuffled"))
            assert test==late["primary_criterion"][scope]
        checks[scope]=dict(ships=n,area_km2=area,allowed_extra=int(area//1000),
                           at_80_percent_extra={a:at80(a) for a in arms},
                           frozen_points={a:{k:None if r is None else
                                         {"hits":r["tp"],"extra":r["fp"],"roles":r["breakdown"]}
                                         for k,r in info["models"][a]["locked"].items()} for a in arms})
    # None of this historical batch requires fallback. Exercise the production entry point
    # with missing geometry wherever the local score would otherwise change, including all absent.
    test_counts=[]
    for source_index in (np.array([0,-1,0,-1,0]),np.full(5,-1)):
        base=np.c_[np.arange(5,dtype="float32")-.5,np.arange(5),np.arange(5)]
        col=np.where(source_index>=0,np.array([20.,50.,250.,400.,482.]),np.nan)
        tables={a:np.arange(13,dtype="float64")[None,:]*(j+1) for j,a in enumerate(ARMS)}
        def in_memory(name,*args,**kwargs):
            if name.name.endswith("_columns.npz"):
                return nullcontext(dict(source=source_index,col=col))
            if name.name.endswith("_cal_scores.npz"):
                return nullcontext(dict(base=base))
            return nullcontext(tables)
        with patch.object(production.np,"load",side_effect=in_memory):
            _,_,probe=production.read_scores(data,DAYS[0],"cal")
        good=source_index>=0
        for a in probe:
            assert np.array_equal(probe[a][~good],base[~good,0])
        if good.any():
            assert np.any(probe["paired"][good]!=base[good,0])
        test_counts.append(int((~good).sum()))
    output=dict(version=1,scope="Four public development dates. FFT, NumPy CNN and 13-band logits on a fixed sample of 3 observed charts/day; all candidates, scores, roles, chart-wise permutations, sea-mask cells, thresholds and fixed criteria fully replayed.",
                original_ground_scores_exact=True,seven_arms_and_seven_shuffles_plus_base=15,
                production_candidate_scores_match_independent_replay_bit_for_bit=True,
                observed_missing_chart_candidates_by_six_domain_occurrences=sum(x["fallback"] for x in verified.values()),
                synthetic_production_fallback_missing_rows=test_counts,
                july_lock_sha256=digest,lock_record_matches_late=True,calibration_thresholds_rederived=3*15,
                fixed_reference_pair_counts_reproduced_all_arms=True,three_confirmatory_passes_scored=False,
                daily_late_curves=daily_count,pooled_early_and_late_curves=pooled_count,
                native_score_checks=native,all_candidate_geometries=geometry,local_fallback_and_permutation=verified,
                pooled_engineering_points=checks)
    (HERE/"sea_verification.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path);parser.add_argument("data",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.project,args.data)
