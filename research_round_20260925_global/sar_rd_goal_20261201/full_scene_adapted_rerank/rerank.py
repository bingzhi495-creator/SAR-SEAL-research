"""Replay early adapted heads, fit the two-score July 19 fusion, and evaluate all calls."""
import argparse
from collections import Counter
import hashlib

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from windows import (CAL,TEST,DATA,HERE,ROOT,READ,WRITE,adapt,curve,extract,fixed,
                     get_truth,map_scope,mark_scene,select,summarize)

METHODS=("base","true","random","fusion")


def models():
    lock=READ(ROOT/"ossdd_adaptation/training_lock.json")
    src=READ(ROOT/"ossdd_source_transfer/training_lock.json")
    training=adapt.table(adapt.EARLY)
    y=training["y"]
    archive=np.load(adapt.OLD/"scores.npz")
    windows=np.load(adapt.OLD/"windows.npz")["prior_stft_power"]
    output,audit={},{}
    for mode in ("true","random"):
        nets=[]
        for seed in adapt.SEEDS:
            name=f"{mode}_early_rd_{seed}.pt"
            if mode=="true":
                path=adapt.CACHE/"weights"/name
                assert adapt.sha(path)==lock["weight_digests"][name]
                net=adapt.Net()
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            elif seed==11:
                path=adapt.CACHE/"weights/random_rd_replay11.pt"
                net=adapt.Net()
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            else:
                net=adapt.load_source("random_initialization",seed,src)
                schedule=adapt.schedule(y,np.arange(len(y)),seed)
                adapt.fit_model(net,training["rd"],y,schedule)
            if mode=="random":
                err=float(np.max(np.abs(adapt.predict(net,windows)-archive[f"prior_stft_power_{seed}"])))
                assert err<2e-6
                audit[str(seed)]=err
            torch.save(net.state_dict(),DATA/name)
            nets.append(net)
        output[mode]=nets
    archive.close()
    return output,audit


def scores(q,nets):
    keep=q["support"]!=0
    result={"base":q["base"]}
    for mode,netlist in nets.items():
        mean=np.mean([adapt.predict(net,q["rank"][keep]) for net in netlist],axis=0)
        result[mode]=q["base"].copy()
        result[mode][keep]=mean
    return result


def training_rows(events,q):
    # Surrogate distinct priorities keep the original stable order and recover candidate indices.
    order=np.argsort(-q["base"],kind="stable")
    n=len(order)
    ordered=[(n-r,q["pos"][i],q["tile"][i]) for r,i in enumerate(order)]
    marks,_=mark_scene(events,ordered)
    return [(order[n-int(priority)],kind) for priority,kind in marks]


def features(s):
    return logit(np.clip(np.column_stack((s["base"],s["true"])),1e-6,1-1e-6))


def train_fusion(events,q,s):
    rows=[(i,k) for i,k in training_rows(events,q) if k!="ignored" and q["support"][i]]
    ix=np.array([i for i,_ in rows])
    y=np.asarray([k=="tp" for _,k in rows])
    z=features(s)[ix]
    scaler=StandardScaler().fit(z)
    model=LogisticRegression(C=1,class_weight="balanced",solver="lbfgs",max_iter=1000).fit(scaler.transform(z),y)
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),
                intercept=float(model.intercept_[0]),benchmark_training_marks=dict(Counter(k for _,k in rows)))


def apply_fusion(q,s,param):
    z=(features(s)-param["mean"])/param["scale"]
    p=expit(z@param["coef"]+param["intercept"])
    return np.where(q["support"]>0,p,s["base"])


def old_window_check(day,q):
    with np.load(ROOT/"gfw_candidate_transfer/private"/(day+".npz")) as prior:
        def key(score,img):
            return float(score),hashlib.sha256(img.tobytes()).digest()
        known={key(s,im) for s,im in zip(prior["base"],prior["rd"])}
        new={key(s,im) for s,im,v in zip(q["base"],q["rank"],q["support"]) if v==1}
        assert len(known)==len(prior["base"]) and known.issubset(new)
        return len(known)


def coverage(events,q):
    refs=np.array([p for k,p in events if k=="ship"])
    tree=cKDTree(refs)
    result={}
    for name,mask in (("all",np.ones(len(q["base"]),bool)),("measured_full",q["support"]>0),("native",q["support"]==1)):
        edges=tree.sparse_distance_matrix(cKDTree(q["pos"][mask]),200,output_type="coo_matrix").tocsr()
        assign=maximum_bipartite_matching(edges,perm_type="column")
        result[name]=dict(ships_with_nearby_center=int((np.diff(edges.indptr)>0).sum()),one_to_one_maximum=int((assign>=0).sum()))
    return result


def evaluate(day):
    lockpath=HERE/"calibration.json"
    if day==TEST and not lockpath.is_file():
        raise ValueError("Earlier calibration must exist")
    lock=READ(lockpath) if day==TEST else {}
    q,admission=extract(day)
    if day==CAL:
        nets,replay=models()
        lock=dict(day=CAL,protocol_sha256=adapt.sha(HERE/"PROTOCOL_ZH.md"),random_replay_max_abs=replay,
                  weight_hashes={p.name:adapt.sha(p) for p in sorted(DATA.glob("*.pt"))})
    else:
        nets={}
        assert lock["protocol_sha256"]==adapt.sha(HERE/"PROTOCOL_ZH.md")
        for mode in ("true","random"):
            nets[mode]=[]
            for seed in adapt.SEEDS:
                path=DATA/f"{mode}_early_rd_{seed}.pt"
                assert adapt.sha(path)==lock["weight_hashes"][path.name]
                net=adapt.Net()
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                nets[mode].append(net)
    s=scores(q,nets)
    events=get_truth(day)
    ships=sum(k=="ship" for k,_ in events)
    _,_,area=map_scope(day)
    if day==CAL:
        lock["fusion"]=train_fusion(events,q,s)
        lock["thresholds"]={}
    s["fusion"]=apply_fusion(q,s,lock["fusion"])
    np.savez(DATA/(day+"_scores.npz"),**s)
    result=dict(day=day,area_km2=area,reference_roles=dict(Counter(k for k,_ in events)),admission=admission,
                matched_legacy_rank_windows=old_window_check(day,q),coverage=coverage(events,q),methods={})
    prior=READ(ROOT/"combined_rd_models"/f"result_{day}.json")["models"]["box"]
    for name in METHODS:
        marks,merged=mark_scene(events,list(zip(s[name],q["pos"],q["tile"])))
        points=curve(marks,ships,area)
        if day==CAL:
            cut=select(points)
            lock["thresholds"][name]={k:cut[k] for k in ("strict","first80")}
        cuts=lock["thresholds"][name]
        ap=summarize(marks,ships,area)["interpolated_ap"]
        record=dict(cross_crop_merges=merged,interpolated_AP=ap,all_candidates=points[-1],
                    operating_points={k:fixed(marks,ships,area,t) for k,t in cuts.items()})
        if name=="base":
            assert record["all_candidates"]==prior["all_candidates"] and ap==prior["interpolated_AP"]
            assert all(record["operating_points"][k]==prior["operating_points"][k] for k in cuts)
        result["methods"][name]=record
    if day==CAL:
        WRITE(lockpath,lock)
    result["calibration_sha256"]=adapt.sha(lockpath)
    WRITE(HERE/f"result_{day}.json",result)
    print(day,admission,{k:r["interpolated_AP"] for k,r in result["methods"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day",choices=(CAL,TEST))
    args=parser.parse_args()
    DATA.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    evaluate(args.day)

