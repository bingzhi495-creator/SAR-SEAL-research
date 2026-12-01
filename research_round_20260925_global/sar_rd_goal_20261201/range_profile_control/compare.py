"""Predict focused range-band features with intensity summaries or CNN features in the same coordinates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_band_alignment"))
import alignment as base
import pair_check as original

ACTIVE={"all":np.arange(13),"interior_without_center":np.array([2,3,4,5,7,8,9,10])}
NAMES=("brightness16","brightness16_wrong","brightness30","brightness30_wrong",
       "cnn","cnn_wrong","joint","joint_random_cnn","early_fixed","zero")


def profiles(x,width):
    results=[]
    x=np.asarray(x,dtype="f8")
    assert x.shape[1:]==(64,64) and np.all(np.isfinite(x))
    for j in range(13):
        lo,hi=(4*j,4*j+16) if width==16 else (max(0,4*j-7),min(64,4*j+23))
        roi=x[:,:,lo:hi].reshape(len(x),-1)
        a,b=np.quantile(roi,[.1,.9],axis=1,method="linear")
        results.append(np.column_stack((roi.mean(1),roi.std(1),a,b,roi.max(1))))
    return np.stack(results,axis=1)


def fit_ridge(x,f):
    x=x.reshape(-1,x.shape[-1])
    f=f.reshape(-1,f.shape[-1])
    gram=x.T@x/len(x)+.1*np.eye(x.shape[1])
    return np.linalg.solve(gram,x.T@f/len(x))


def prep_stats(early,held):
    fit,widths={},{}
    for width in (16,30):
        e=profiles(early,width)
        h=profiles(held,width)
        scaled,mu,sd=base.normalize(e)
        fit[width]=scaled
        widths[width]=(h-mu)/sd
        assert np.allclose(profiles(held[:2,::-1,:],width),h[:2],atol=1.e-13,rtol=0)
    return fit,widths


def mse(p,f):
    return ((p-f)**2).mean(axis=(1,2))


def metrics(p,f,sw,active):
    p,obs=p[:,active],f[:,active]
    mirrored=f[:,12-active]
    own=mse(p,obs)
    m=float(own.mean());target_power=float((obs**2).mean());pred_power=float((p**2).mean())
    dot=float((p*obs).mean())
    assert np.isclose(m,target_power+pred_power-2*dot,rtol=1.e-10,atol=1.e-12)
    wrong=np.full(len(p),np.nan)
    for key in np.unique(sw):
        idx=np.flatnonzero(sw==key)
        if len(idx)<2:
            continue
        a,b=p[idx],obs[idx]
        # All other charts from that date/swath with the same range-band index.
        sum_power=(b*b).sum(axis=0)
        other_energy=(sum_power[None]-(b*b))/(len(idx)-1)
        others=(b.sum(axis=0,keepdims=True)-b)/(len(idx)-1)
        wrong[idx]=(a*a+other_energy-2*a*others).mean(axis=(1,2))
    ok=np.isfinite(wrong)
    angle=dot/np.sqrt(pred_power*target_power) if min(pred_power,target_power)>1.e-20 else None
    return dict(charts=len(p),wrong_eligible=int(ok.sum()),correct_mse=m,
                wrong_chart_mse=float(wrong[ok].mean()) if ok.any() else None,
                correct_mse_on_wrong_eligible=float(own[ok].mean()) if ok.any() else None,
                reflected_mse=float(mse(p,mirrored).mean()),zero_prediction_mse=target_power,
                r2_vs_zero=float(1-m/target_power) if target_power>1.e-20 else None,
                pred_to_observed_energy=pred_power/target_power if target_power>1.e-20 else None,
                directional_cosine=angle)


def predictions(early_x,held_x,f,er,hr,wrong,sw_train,sw_held,state):
    mappings={}
    for width in (16,30):
        for label,y in ((f"brightness{width}",f),(f"brightness{width}_wrong",f[wrong])):
            b=fit_ridge(early_x[width],y)
            mappings[label]=(early_x[width]@b,held_x[width]@b)
    mappings["cnn"]=(er@state["paired"],hr@state["paired"])
    mappings["cnn_wrong"]=(er@state["wrong_chart"],hr@state["wrong_chart"])
    both=np.concatenate((early_x[30],er),axis=2)
    apply=np.concatenate((held_x[30],hr),axis=2)
    mixed=np.concatenate((early_x[30],er[wrong]),axis=2)
    for name,x in (("joint",both),("joint_random_cnn",mixed)):
        b=fit_ridge(x,f)
        # At evaluation both models use measured signals from the same chart.
        mappings[name]=(both@b,apply@b)
    pattern={k:f[sw_train==k].mean(0) for k in np.unique(sw_train)}
    assert set(sw_held)<=set(pattern)
    mappings["early_fixed"]=(np.asarray([pattern[k] for k in sw_train]),np.asarray([pattern[k] for k in sw_held]))
    mappings["zero"]=(np.zeros_like(f),np.zeros_like(mappings["cnn"][1]))
    assert set(mappings)==set(NAMES)
    return mappings


def datasets(project,data,external):
    if not external:
        d,sw,s,r=original.holdout(project,data)
        return {"historical":(d,sw,s,r)}
    root=data/"external_range_pair"
    admission=json.loads((HERE.parent/"external_range_pair/admission.json").read_bytes())
    out={}
    seen=set()
    alias={}
    for split in ("val","test"):
        with np.load(root/f"{split}_admitted.npz",allow_pickle=False) as z:
            d,sw,s,r=z["day"],z["swath"],z["focus"],z["rd"]
            products,sizes=z["product"],z["slc_size"]
            for product,k in zip(products,z["key"]):
                assert (product,k) not in seen
                seen.add((product,k))
        assert set(d).isdisjoint(set(base.HISTORY)|set(base.DAYS))
        counts={str(k):int(np.sum(d==k)) for k in np.unique(d)}
        assert counts==admission["split"][split]["days"]
        assert s.shape==r.shape==(len(d),64,64) and np.isfinite(s).all() and np.isfinite(r).all()
        assert np.isin(sizes,(512,513)).all()
        for product in np.unique(products):
            alias.setdefault(product,len(alias)+1)
            for size in (512,513):
                use=(products==product)&(sizes==size)
                if use.any():
                    key=f"{split}_product{alias[product]}_"+("native512" if size==512 else "top_left513")
                    out[key]=(d[use],sw[use],s[use],r[use])
    return out


def run(project,data,external):
    keys,td,ts,early_s,early_r=base.early(data)
    assert len(keys)==len(set(keys))==471
    swapped,changed=base.derange(td,ts)
    assert changed==len(td) and np.all(swapped!=np.arange(changed))
    prior=json.loads((base.HERE/"pair_check.json").read_bytes()) if not external else None
    groups=datasets(project,data,external)
    output={}
    for partition,(days,sw,s,r) in groups.items():
        ef,tf=prep_stats(early_r,r)
        report={};coverage={}
        for d in np.unique(days):
            take=days==d;coverage[d]={str(k):int(np.sum(take&(sw==k))) for k in np.unique(sw[take])}
        for seed,net in zip((23,47,89),base.load_weights(data/"native_rd_empty_training","empty")):
            with np.load(data/base.HERE.name/f"seed_{seed}.npz") as z:
                state={k:z[k] for k in z.files}
            f=(base.features(early_s,net)-state["mu_s"])/state["sd_s"]
            h=(base.features(s,net)-state["mu_s"])/state["sd_s"]
            er=(base.features(early_r,net)-state["mu_r"])/state["sd_r"]
            hr=(base.features(r,net)-state["mu_r"])/state["sd_r"]
            maps=predictions(ef,tf,f,er,hr,swapped,ts,sw,state)
            report[seed]={}
            for d in np.unique(days):
                use=days==d;methods={}
                for name,(train_pred,test_pred) in maps.items():
                    levels={}
                    for mode in original.CENTERS:
                        pred=original.remove_edge(test_pred[use],train_pred,sw[use],ts,mode)
                        obs=original.remove_edge(h[use],f,sw[use],ts,mode)
                        levels[mode]={k:metrics(pred,obs,sw[use],idx) for k,idx in ACTIVE.items()}
                        if prior is not None and name in ("cnn","cnn_wrong"):
                            k="paired" if name=="cnn" else "wrong_chart"
                            for band,row in levels[mode].items():
                                old=prior["values"][str(seed)][d][k][mode][band]
                                for field,val in row.items():
                                    assert np.isclose(val,old[field],rtol=1e-9,atol=1e-11),field
                    methods[name]=levels
                report[seed][d]=methods
        output[partition]=dict(coverage_by_day_swath=coverage,values=report)
    name="external.json" if external else "historical.json"
    base.write(HERE/name,dict(early_charts=len(keys),early_bands=len(keys)*13,training_pairs_deranged=changed,
        features_invariant_to_doppler_row_permutation=dict(brightness_profiles=True,cnn=False),
        result=output))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    p.add_argument("--external",action="store_true")
    a=p.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        run(a.project,a.data,a.external)
