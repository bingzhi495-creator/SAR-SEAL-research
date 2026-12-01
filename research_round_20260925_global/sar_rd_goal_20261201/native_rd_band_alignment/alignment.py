"""Pair source and native features of nominal range bands; keep all fitted matrices local."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_candidate_band"))
from bands import DAYS,folder,load_weights,rd_view,write

HISTORY=("20200407","20200421","20200511","20200514","20200630")
ARMS=("source","matched_moments","coral","paired","wrong_chart","reflected_fit","target")


def features(x,net):
    with torch.inference_mode():
        chunks=[]
        for batch in torch.from_numpy(np.ascontiguousarray(x,dtype="f4")[:,None]).split(64):
            h=net.layers(batch)
            bands=[]
            for j in range(13):
                block=h[:,:,:,j:j+4]
                bands.append(torch.cat((block.mean((2,3)),block.amax((2,3))),dim=1))
            chunks.append(torch.stack(bands,dim=1).numpy())
    return np.concatenate(chunks).astype("f8")


def early(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z,np.load(data/"native_rd_bag_expansion/derived/extra.npz") as e,np.load(data/"native_rd_bag_sar_transfer/derived/source.npz") as f:
        train=np.isin(z["day"],HISTORY)
        assert np.array_equal(z["key"],f["key"]) and np.array_equal(e["key"],f["extra_key"])
        assert np.isin(e["day"],HISTORY).all()
        return (np.r_[z["key"][train],e["key"]],np.r_[z["day"][train],e["day"]],
                np.r_[z["swath"][train],e["swath"]],np.concatenate((f["x"][train],f["extra_x"])),
                np.concatenate((z["x"][train],e["x"])))


def band_classes(keys,project):
    table=json.loads((project/"engineering_local/train_val_event_map.json").read_bytes())["events_by_product"]
    known=np.zeros((len(keys),13,2),int)
    for i,key in enumerate(keys):
        xml=ET.parse(project/f"intake_local/full_labels/train/DB_OPENSAR_VD_{key}.xml").getroot()
        product=xml.findtext("SARData/SARProduct")
        assert product.split("_")[5][:8] in HISTORY
        for obj in xml.findall(".//List_of_ships/Ship"):
            c=obj.find("Centroid_Position")
            lat,lon=float(c.findtext("Latitude")),float(c.findtext("Longitude"))
            ev=table[product][f"{lat:.7f},{lon:.7f}"]
            assert ev["confidence"] in ("HIGH","MEDIUM") and ev["is_vessel"] is not None
            col=float(c.findtext("Scene_Sample"))-1
            starts=np.arange(13)*32
            take=(starts<=col+.5)&(col+.5<starts+128)
            assert take.any()
            known[i,take,int(ev["is_vessel"])]+=1
    present=known>0
    # 0: no registered reference, 1: only explicit nonships, 2: only ships, 3: mixed.
    label=present[:,:,0].astype(int)+2*present[:,:,1]
    w=np.zeros(label.shape)
    for cls,mass in ((0,.25),(1,.25),(2,.5)):
        hit=label==cls
        counts=hit.sum(1,keepdims=True)
        w+=len(keys)*mass*hit/np.maximum(counts,1)/np.count_nonzero(counts)
        assert abs(w[hit].sum()-len(keys)*mass)<1e-8
    return label,w


def normalize(v):
    mu=v.mean((0,1));sd=v.std((0,1))
    sd=np.where(sd>1e-6,sd,1.)
    return (v-mu)/sd,mu,sd


def linear_head(v, cls, weight):
    used=weight>0
    model=LogisticRegression(C=1.,max_iter=1500,solver="lbfgs",tol=1e-8)
    model.fit(v[used],cls[used]==2,sample_weight=weight[used])
    return model.coef_[0],model.intercept_[0]


def covariance(v):
    mat=v.reshape(-1,v.shape[-1])
    return mat.T@mat/len(mat)


def power(mat,p):
    vals,vecs=np.linalg.eigh(mat)
    assert vals.min()>0
    return (vecs*vals**p)@vecs.T


def derange(day,swath):
    rng=np.random.default_rng(3011);idx=np.arange(len(day));changed=0
    for d,s in sorted(set(zip(day,swath))):
        items=rng.permutation(np.flatnonzero((day==d)&(swath==s)))
        if len(items)>1:
            idx[items]=np.roll(items,1);changed+=len(items)
    assert np.array_equal(day,day[idx]) and np.array_equal(swath,swath[idx])
    return idx,changed


def fit(project,data):
    torch.set_num_threads(2)
    keys,day,sw,s,r=early(data)
    labels,w=band_classes(keys,project)
    wrong,nchanged=derange(day,sw)
    I=np.eye(48)
    cache=data/HERE.name;cache.mkdir(exist_ok=True)
    seeds=[]
    for seed,net in zip((23,47,89),load_weights(data/"native_rd_empty_training","empty")):
        fs,mu_s,sd_s=normalize(features(s,net))
        fr,mu_r,sd_r=normalize(features(r,net))
        bx,b0=linear_head(fs,labels,w)
        rx,r0=linear_head(fr,labels,w)
        cr,cs=covariance(fr),covariance(fs)
        fit_rows=fr.reshape(-1,48)
        targets={"paired":fs,"wrong_chart":fs[wrong],"reflected_fit":fs[:,::-1]}
        mats={k:np.linalg.solve(cr+.1*I,fit_rows.T@y.reshape(-1,48)/len(fit_rows)) for k,y in targets.items()}
        mats["coral"]=power(cr+.1*I,-.5)@power(cs+.1*I,.5)
        mats["matched_moments"]=I
        np.savez_compressed(cache/f"seed_{seed}.npz",mu_s=mu_s,sd_s=sd_s,mu_r=mu_r,sd_r=sd_r,
            source_w=bx,source_b=b0,target_w=rx,target_b=r0,**mats)
        seeds.append(dict(seed=seed,source_feature_dimensions=fs.shape[-1],target_feature_dimensions=fr.shape[-1],
            raw_regularized_rd_covariance_condition=float(np.linalg.cond(cr+.1*I))))
    write(HERE/"fit.json",dict(early_chips=len(keys),bands_per_chip=13,aligned_pairs=len(keys)*13,
        class_counts=dict(Counter(map(str,labels.ravel()))),class_weights={k:float(w[labels==i].sum()) for i,k in enumerate(
            ("no_registered_reference","only_nonship","only_ship","mixed"))},wrong_chart_changed=nchanged,
        fit_dates=list(HISTORY),date_swath_preserved=True,seeds=seeds))


def projection(f,params,arm):
    if arm=="source":
        return (f-params["mu_s"])/params["sd_s"]
    v=(f-params["mu_r"])/params["sd_r"]
    return v if arm=="target" else v@params[arm]


def charts(project,data):
    from scipy.special import expit,logit
    torch.set_num_threads(2)
    cache=data/HERE.name
    nets=load_weights(data/"native_rd_empty_training","empty")
    for d in DAYS:
        with np.load(data/"native_rd_candidate_band"/f"{d}_bands.npz") as b:ids,valid=b["ids"],b["valid"]
        paths={int(p.name.split("-VD_")[1].split("_")[0]):p for p in (folder(project,d)/"native").glob("*-vh-*-VD_*_rescaled.npy")}
        xs=np.stack([rd_view(np.load(paths[k],mmap_mode="r",allow_pickle=False))[0] for k in ids[valid]])
        probs={k:[] for k in ARMS}
        for seed,net in zip((23,47,89),nets):
            v=features(xs,net)
            with np.load(cache/f"seed_{seed}.npz") as st:
                pp={k:st[k] for k in st.files}
            for arm in ARMS:
                head="target" if arm=="target" else "source"
                fitted=projection(v,pp,arm)@pp[head+"_w"]+pp[head+"_b"]
                probs[arm].append(expit(fitted))
        records={}
        for arm,p in probs.items():
            v=np.full((len(ids),13),np.nan)
            v[valid]=logit(np.clip(np.mean(p,axis=0),1e-12,1-1e-12))
            records[arm]=v
        np.savez_compressed(cache/f"{d}_scores.npz",**records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("fit","charts"))
    p.add_argument("project",type=Path);p.add_argument("data",type=Path);a=p.parse_args()
    (fit if a.stage=="fit" else charts)(a.project,a.data)
