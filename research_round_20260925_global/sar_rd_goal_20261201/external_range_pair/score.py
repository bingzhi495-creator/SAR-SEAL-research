"""Evaluate frozen range-band coordinates on independently admitted OpenSAR flood acquisitions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"native_rd_band_alignment"))
import alignment
import pair_check as previous
from admit import members

SPLITS = ("test","val")
ARMS = previous.ARMS
MODES = ("original","within_chart","early_swath_edge_removed","product_swath_edge_removed")


def load_views(data):
    admission = json.loads((HERE/"admission.json").read_bytes())
    blobs=[]
    for part in SPLITS:
        with np.load(data/HERE.name/(part+"_admitted.npz"),allow_pickle=False) as z:
            blob={k:z[k] for k in ("focus","focus_tr","focus_bl","focus_br","slc_size","rd","product","day","swath","key")}
        n=len(blob["key"])
        assert n==len(set(blob["key"]))==admission["split"][part]["admitted"]
        assert set(blob["slc_size"])<=set((512,513))
        for k in ("focus","rd","focus_tr","focus_bl","focus_br"):
            assert blob[k].shape==(n,64,64) and np.isfinite(blob[k]).all()
            assert np.max(np.abs(blob[k]))<=1.00001
        original = blob["slc_size"]==512
        for k in ("focus_tr","focus_bl","focus_br"):
            assert np.array_equal(blob[k][original],blob["focus"][original])
        for prod,day in zip(blob["product"],blob["day"]):
            assert prod.split("_")[5][:8]==day and day not in alignment.HISTORY
        need=dict(zip(blob["key"],blob["product"]))
        scenes={}
        def scenario(name,size,tf,item):
            key=Path(name).stem.split("_")[-1]
            if not name.endswith(".xml") or key not in need:return
            root=ElementTree.parse(tf.extractfile(item))
            assert root.findtext("SARData/SARProduct")==need[key] and key not in scenes
            scenes[key]=root.findtext("ProcessingData/StatisticsReport/SeaArea/Scenario")
        archive=data/HERE.name/f"{part}_labels_{admission['split'][part]['archive_prefix_bytes']['labels']}.zst"
        members(archive,True,scenario)
        blob["scene"]=np.array([scenes[k] for k in blob["key"]])
        assert dict(Counter(blob["scene"]))==admission["split"][part]["scene"]
        blob["split"]=np.full(n,part)
        blobs.append(blob)
    all_data={k:np.concatenate([blob[k] for blob in blobs]) for k in blobs[0]}
    n=len(all_data["day"])
    # By split as well as by full source product: different acquisitions on one date cannot be paired.
    split,prod,sw,day=[all_data[k] for k in ("split","product","swath","day")]
    order={p:i+1 for i,p in enumerate(sorted(set(prod)))}
    group=np.array([f"S{size}/{p}/{d}/P{order[k]:02d}/IW{s}" for size,p,d,k,s in zip(all_data["slc_size"],split,day,prod,sw)])
    duplicate=[]
    for a,b in zip(all_data["focus"],all_data["rd"]):
        h=sha256(a.tobytes());h.update(b.tobytes());duplicate.append(h.digest())
    assert len(set(duplicate))==n,"Exact repeated paired tensors; resolve cohorts before pooling."
    groups=Counter(group)
    valid=np.array([groups[k]>=2 for k in group])
    counts={part:dict(admitted=int(np.sum(split==part)), eligible_for_wrong_chart=int(np.sum(valid&(split==part))),
                 days=sorted(set(day[split==part])),products=len(set(prod[split==part])),
                 scenario=admission["split"][part]["scene"]) for part in SPLITS}
    acquisition_sets=[set(prod[split==part]) for part in SPLITS]
    coverage=dict(by_source=counts,by_native_size={str(sz):dict(admitted=int(np.sum(all_data["slc_size"]==sz)),
                       eligible=int(np.sum((all_data["slc_size"]==sz)&valid))) for sz in (512,513)},
                  by_product_swath={str(k):int(groups[k]) for k in sorted(groups)},
                  withheld_singleton_groups=[str(k) for k in sorted(groups) if groups[k]==1],
                  all_admitted=int(n),eligible_charts=int(valid.sum()),distinct_products=len(set(prod)),
                  actual_dates=sorted(set(day)),shared_products_across_splits=len(set.intersection(*acquisition_sets)),
                  exact_repeat_pairs=0)
    sg = np.array([k+"/"+s for k,s in zip(group,all_data["scene"])])
    scene_frequency=Counter(sg)
    eligible_scene=np.array([scene_frequency[k]>=2 for k in sg])
    coverage["same_scenario_secondary_counts"]={f"S{n}/{s}":dict(admitted=int(np.sum((all_data["slc_size"]==n)&(all_data["scene"]==s))),
        eligible=int(np.sum((all_data["slc_size"]==n)&(all_data["scene"]==s)&eligible_scene)))
        for n in (512,513) for s in sorted(set(all_data["scene"]))}
    return all_data, group, valid, coverage


def contributions(p,f,group,active):
    """Per-chart within-group sufficient statistics; every other chart equally weighted conditional on query."""
    x,y=p[:,active],f[:,active]
    correct=np.mean((x-y)**2,axis=(1,2))
    wrong=np.empty(len(x))
    for g in np.unique(group):
        index=np.flatnonzero(group==g)
        assert len(index)>=2
        total=y[index].sum(0)
        energy=np.sum(y[index]**2,axis=(1,2))
        # Average over all eligible targets aside from this query. No random donor choice.
        cross=np.sum(x[index]*(total-y[index]),axis=(1,2))
        wrong[index]=np.mean(x[index]**2,axis=(1,2))+((energy.sum()-energy)-2*cross)/((len(index)-1)*y.shape[1]*y.shape[2])
    flip=np.mean((x-f[:,12-active])**2,axis=(1,2))
    observed=np.mean(y*y,axis=(1,2));estimated=np.mean(x*x,axis=(1,2))
    dot=np.mean(x*y,axis=(1,2))
    assert np.allclose(correct,observed+estimated-2*dot,rtol=1e-9,atol=1e-9) and wrong.min()>-1e-9
    return np.stack([correct,np.maximum(0,wrong),flip,observed,estimated,dot],axis=1)


def metrics(stats,subset):
    x=stats[subset]
    if not len(x):return None
    mse,wrong,rev,obs,pred,dot=np.mean(x,axis=0)
    return dict(charts=len(x),correct_mse=mse,wrong_chart_mse=wrong,reflected_mse=rev,zero_prediction_mse=obs,
                r2_vs_zero=1-mse/obs if obs>0 else None,pred_to_observed_energy=pred/obs if obs>0 else None,
                directional_cosine=dot/np.sqrt(obs*pred) if obs>0 and pred>0 else None,
                charts_correct_better_than_mean_wrong=int(np.sum((x[:,1]-x[:,0])>1e-12*np.maximum(1,np.maximum(x[:,0],x[:,1])))),
                charts_correct_better_than_reflected=int(np.sum((x[:,2]-x[:,0])>1e-12*np.maximum(1,np.maximum(x[:,0],x[:,2])))))


def correct(v,early,mode,group,sw,early_sw):
    if mode=="product_swath_edge_removed":
        out=previous.center(v)
        for g in np.unique(group):
            take=group==g
            assert take.sum()>=2
            out[take]-=out[take].mean(0)
            assert np.abs(out[take].mean(0)).max()<1e-8
        return out
    return previous.remove_edge(v,early,sw,early_sw,mode)


def macro_seed(records):
    # Equal seeds; retain the separate raw MSE and mean of individual per-seed R².
    if any(x is None for x in records):return None
    return {key:float(np.mean([x[key] for x in records])) if all(x[key] is not None for x in records) else None
            for key in ("correct_mse","wrong_chart_mse","reflected_mse","zero_prediction_mse","directional_cosine",
                        "pred_to_observed_energy","r2_vs_zero")}


def strata(group,original):
    # Construct hierarchy independently in each source size; no headline pools 512 and 513 charts.
    scopes={}
    for gid in sorted(set(original)):
        fields=gid.split("/")
        for j in range(1,len(fields)+1):
            key="/".join(fields[:j])
            scopes[key]=np.array([g==key or g.startswith(key+"/") for g in group],dtype=bool)
    return scopes


def write_results(record):
    """One row per scope, bandwidth, normalization, frozen arm and seed. Validate lossless round trip."""
    details=record.pop("per_seed")
    cols=("charts","correct_mse","wrong_chart_mse","reflected_mse","zero_prediction_mse",
          "r2_vs_zero","pred_to_observed_energy","directional_cosine",
          "charts_correct_better_than_mean_wrong","charts_correct_better_than_reflected")
    record["per_seed_columns"]=["seed","arm","normalization","retained_bands","scope",*cols]
    compact=lambda obj:json.dumps(obj,separators=(",",":"),allow_nan=False,ensure_ascii=False)
    dest=HERE/"results.json"
    lines=["{"]+[compact(k)+":"+compact(v)+"," for k,v in record.items()]
    lines.append('"per_seed_rows":[')
    rows=[]
    for seed,arms in details.items():
        for arm,modes in arms.items():
            for mode,bands in modes.items():
                for band,scopes in bands.items():
                    for scope,result in scopes.items():
                        vals=[None]*len(cols) if result is None else [result[k] for k in cols]
                        rows.append(compact([seed,arm,mode,band,scope,*vals]))
    lines.extend([",\n".join(rows),"]}"])
    dest.write_text("\n".join(lines)+"\n",encoding="utf8")
    saved=json.loads(dest.read_bytes())
    assert len(saved["per_seed_rows"])==len(rows) and all(saved[k]==json.loads(compact(v)) for k,v in record.items())
    for seed,arm,mode,band,scope,*vals in saved["per_seed_rows"]:
        back=None if vals[0] is None else dict(zip(cols,vals))
        assert back==details[seed][arm][mode][band][scope]


def evaluate(data):
    all_data,g,ok,coverage=load_views(data)
    if not ok.any():
        alignment.write(HERE/"results.json",dict(coverage=coverage,values=None,
                        reason="No non-singleton split/product/swath group; paired error not estimable."))
        return
    split,day,sw,group=[v[ok] for v in (all_data["split"],all_data["day"],all_data["swath"],g)]
    scopes=strata(group,g)
    _,early_day,early_sw,early_s,early_r=alignment.early(data)
    assert len(early_day)==471 and not set(early_day)&set(all_data["day"])
    assert set(sw)<=set(early_sw)
    torch.set_num_threads(2)
    values={}; sensitivity={}; scene_sensitivity={}; dev=np.zeros(2)
    ckpt=data/"native_rd_band_alignment"
    for seed,net in zip(previous.SEEDS,alignment.load_weights(data/"native_rd_empty_training","empty")):
        with np.load(ckpt/f"seed_{seed}.npz") as z:state={k:z[k] for k in z.files}
        early_f,early_rd,ef,er=[alignment.features(v,net) for v in (early_s,early_r,all_data["focus"][ok],all_data["rd"][ok])]
        early_f=(early_f-state["mu_s"])/state["sd_s"]
        truth=(ef-state["mu_s"])/state["sd_s"]
        values[seed]={}
        for arm in ARMS:
            pred=previous.predict_features(er,state,arm)
            old=previous.predict_features(early_rd,state,arm)
            values[seed][arm]={}
            for mode in MODES:
                obs=correct(truth,early_f,mode,group,sw,early_sw)
                x=correct(pred,old,mode,group,sw,early_sw)
                level={}
                measures={"all":np.arange(13),"interior_except_center":np.array([2,3,4,5,7,8,9,10])}
                for breadth,active in measures.items():
                    totals=contributions(x,obs,group,active)
                    outputs={k:metrics(totals,v) for k,v in scopes.items()}
                    if np.mean(x[:,active]**2)>0 and np.mean(obs[:,active]**2)>0:
                        audited=previous.errors(x,obs,group,active)
                        for j,name in enumerate(("wrong_chart_mse","reflected_mse")):
                            val=metrics(totals,np.ones(len(totals),bool))[name]
                            dev[j]=max(dev[j],abs(audited[name]-val))
                            assert np.isclose(val,audited[name],rtol=1e-9,atol=1e-10)
                    level[breadth]=outputs
                values[seed][arm][mode]=level
        use513=all_data["slc_size"][ok]==513
        regions=all_data["scene"][ok]
        geo=np.array([k+"/"+kind for k,kind in zip(group,regions)])
        enough=np.array([np.count_nonzero(geo==k)>=2 for k in geo])
        scene_sensitivity[seed]={k:None for k in coverage["same_scenario_secondary_counts"]}
        if enough.any():
            view=previous.predict_features(er[enough],state,"paired")
            x=correct(view,None,"product_swath_edge_removed",geo[enough],None,None)
            y=correct(truth[enough],None,"product_swath_edge_removed",geo[enough],None,None)
            stats=contributions(x,y,geo[enough],np.arange(13))
            sz=all_data["slc_size"][ok][enough]
            for n in (512,513):
                for kind in sorted(set(all_data["scene"])):
                    scene_sensitivity[seed][f"S{n}/{kind}"]=metrics(stats,(sz==n)&(regions[enough]==kind))
        sensitivity[seed]={}
        if use513.any():
            gx=group[use513]
            scope513=strata(gx,g[all_data["slc_size"]==513])
            pr=previous.predict_features(er[use513],state,"paired")
            p=correct(pr,None,"product_swath_edge_removed",gx,None,None)
            for tag,k in (("top_left","focus"),("top_right","focus_tr"),("bottom_left","focus_bl"),("bottom_right","focus_br")):
                ff=(alignment.features(all_data[k][ok][use513],net)-state["mu_s"])/state["sd_s"]
                f=correct(ff,None,"product_swath_edge_removed",gx,None,None)
                totals=contributions(p,f,gx,np.arange(13))
                row={k:metrics(totals,m) for k,m in scope513.items()}
                if tag=="top_left":
                    ordinary=values[seed]["paired"]["product_swath_edge_removed"]["all"]
                    for name,result in row.items():
                        if result is not None:
                            assert np.isclose(result["correct_mse"],ordinary[name]["correct_mse"],atol=1e-8,rtol=1e-7)
                sensitivity[seed][tag]=row
        print("scored frozen representation",seed,flush=True)
    headline={}
    for arm in ARMS:
        headline[arm]={k:macro_seed([values[s][arm]["product_swath_edge_removed"]["all"][k] for s in previous.SEEDS])
                       for k in scopes}
    write_results(dict(coverage=coverage,train_charts=471,fit_dates=alignment.HISTORY,
                    seeds=previous.SEEDS,normalization="frozen early vessel data means and standard deviations",
                    grouping="publication split, complete product, and sub-swath; omit singleton groups before estimating common band pattern",
                    independently_checked_wrong_and_reflected_mse_max_abs=dev.tolist(),primary_scope="S512, equal per-chart weights; S513 shown separately with four corner-aligned source crops and identical full RD",
                    macro_seed_double_centered=headline,per_seed=values,source_513_corner_sensitivity=sensitivity,
                    secondary_same_land_or_sea_group=scene_sensitivity,uses_flood_or_ship_labels=False,
                    tuned_on_external=False,sea_detection_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    evaluate(p.parse_args().data)
