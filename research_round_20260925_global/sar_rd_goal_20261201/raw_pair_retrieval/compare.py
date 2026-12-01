"""Compare registered, parameter-free spatial similarities and frozen paired embeddings on identical candidates."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"paired_semantic_space"
sys.path.insert(0,str(SOURCE))
from fit import CHECK,SEEDS,Encoder,encode,windows,retrieve
from support import support,transform

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")

def pixel_vectors(x,mask,block,correlation):
    n=len(x)
    x=x.astype("f8")
    if block==1:
        vec=x[:,mask].copy()
    else:
        tiles=mask.reshape(32//block,block,32//block,block)
        keep=tiles.all((1,3))
        assert np.array_equal(keep,tiles.any((1,3)))
        cells=x.reshape(n,32//block,block,32//block,block).mean((2,4))
        vec=cells[:,keep]
    if correlation:vec-=vec.mean(axis=1,keepdims=True)
    norm=np.linalg.norm(vec,axis=1,keepdims=True)
    return np.divide(vec,norm,out=np.zeros_like(vec),where=norm>0),int((norm==0).sum())

def matches(sim,labels):
    n=len(labels)
    same=labels[:,None]==labels[None,:]
    count=same.sum(axis=1)
    target=np.diag(sim)[:,None]
    greater=((sim>target)&same).sum(axis=1)
    equal=((sim==target)&same).sum(axis=1)
    eligible=count>=2
    assert (equal>=1).all() and eligible.any() and np.isfinite(sim).all()
    credited=(greater==0)/equal
    ranks=1+greater+(equal-1)/2
    def summarize(take):
        if not take.any():return dict(queries=0,top1=None,expected_hits=None,median_rank=None,chance=None)
        return dict(queries=int(take.sum()),top1=float(credited[take].mean()),expected_hits=float(credited[take].sum()),
            median_rank=float(np.median(ranks[take])),chance=float((1/count[take]).mean()),
            fractionally_credited_queries=int(((credited[take]>0)&(credited[take]<1)).sum()))
    pooled=summarize(eligible)
    oracle=retrieve(sim,labels,True)
    assert all(pooled[key]==val for key,val in oracle.items())
    return dict(pooled=pooled,ship=summarize(eligible&(labels==1)),explicit_nonship=summarize(eligible&(labels==0))),credited[eligible]

def transitions(pixel,model):
    assert len(pixel)==len(model)
    binary=np.isin(pixel,(0.,1.)) & np.isin(model,(0.,1.))
    return dict(queries=len(pixel),both_top=int(((pixel==1)&(model==1)&binary).sum()),
        pixel_only=int(((pixel==1)&(model==0)&binary).sum()),model_only=int(((pixel==0)&(model==1)&binary).sum()),
        neither=int(((pixel==0)&(model==0)&binary).sum()),partial_tie_rows=int((~binary).sum()),
        pixel_credit_on_partial_rows=float(pixel[~binary].sum()),model_credit_on_partial_rows=float(model[~binary].sum()),
        mean_model_minus_pixel_credit=float((model-pixel).mean()))

def run(data):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    models={}
    for seed in SEEDS:
        net=Encoder()
        net.load_state_dict(torch.load(data/SOURCE.name/f"paired_{seed}.pt",weights_only=True,map_location="cpu"))
        models[seed]=net.eval()
    previous=read(SOURCE/"window_results.json")
    ablation=read(SOURCE/"support_results.json")
    result={};paired={};checks={};corners_summary={}
    configs=[("pixel_cosine",1,False),("pixel_correlation",1,True),("block2_cosine",2,False),("block4_cosine",4,False)]
    for day in CHECK:
        z=windows(day);y=z["y"]
        assert z["rd"].shape==z["focused"].shape==(len(y),32,32) and set(np.unique(y))=={0,1}
        assert all(np.isfinite(z[k]).all() for k in ("rd","focused"))
        for k in ("rd","focused"):
            flat=z[k].reshape(len(y),-1)
            own=((rankdata(flat,axis=1,method="average")-.5)*2/1024-1).astype("f4")
            assert np.array_equal(own,flat)
        result[day]={};paired[day]={};checks[day]={}
        for key,mask in support().items():
            a,b=[transform(z[k],mask) for k in ("rd","focused")]
            fields={};credits={};degen={}
            for method,down,center in configs:
                qa,za=pixel_vectors(a,mask,down,center);qb,zb=pixel_vectors(b,mask,down,center)
                fields[method],credits[method]=matches(qa@qb.T,y)
                degen[method]=dict(rd=za,focused=zb)
            assert np.allclose(credits["pixel_cosine"],credits["pixel_correlation"],rtol=0,atol=0)
            cnn={};cm={}
            for seed,net in models.items():
                _,q=encode(net,a);_,t=encode(net,b)
                cm[seed],c=matches(q@t.T,y)
                cnn[seed]=c
                orig=cm[seed]["pooled"]
                if key=="full":
                    known=previous["seeds"][str(seed)]["paired"]["by_day"][day]["within_class"]
                    assert all(orig[metric]==val for metric,val in known.items())
                if day in ablation:
                    old=ablation[day][key]["paired"]["top1_by_seed"][list(SEEDS).index(seed)]
                    assert orig["top1"]==old
            means={scope:float(np.mean([cm[seed][scope]["top1"] for seed in SEEDS])) for scope in ("pooled","ship","explicit_nonship") if all(cm[seed][scope]["top1"] is not None for seed in SEEDS)}
            fields["cnn_by_seed"]=cm
            fields["cnn_mean_of_seed_top1"]=means
            result[day][key]=fields
            paired[day][key]={seed:transitions(credits["pixel_cosine"],c) for seed,c in cnn.items()}
            checks[day][key]=dict(constant_vectors=degen,number_of_spatial_pixels=int(mask.sum()),
                        zero_similarities_for_constant_vectors=True)
        corners_summary[day]={
            method:float(np.mean([result[day][f"corner{i}"][method]["pooled"]["top1"] for i in range(4)]))
            for method,_,_ in configs}
        corners_summary[day]["cnn_by_seed"]={s:float(np.mean([result[day][f"corner{i}"]["cnn_by_seed"][s]["pooled"]["top1"] for i in range(4)])) for s in SEEDS}
        for grp,v in result[day].items():
            for seed,row in paired[day][grp].items():
                assert row["queries"]==sum(row[k] for k in ("both_top","pixel_only","model_only","neither","partial_tie_rows"))
                delta=v["cnn_by_seed"][seed]["pooled"]["top1"]-v["pixel_cosine"]["pooled"]["top1"]
                assert abs(row["mean_model_minus_pixel_credit"]-delta)<1e-14
        print(day,len(y),result[day]["full"]["pixel_cosine"]["pooled"]["top1"],
              result[day]["full"]["cnn_mean_of_seed_top1"]["pooled"],flush=True)
    write("retrieval.json",result)
    write("paired_changes.json",paired)
    write("corners.json",corners_summary)
    write("verification.json",dict(controls=checks,full_original_cnn_reproduced_for_all_check_dates=True,
         late_support_ablations_reproduced_for_all_original_masks=True,original_fractional_tie_rule_verified=True,
         rank_arrays_from_source_exactly_replayed_and_finite=True,no_fitting=True))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);run(p.parse_args().data)

