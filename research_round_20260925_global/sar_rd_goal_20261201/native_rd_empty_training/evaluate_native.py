"""After focused-domain locks, replay whole known and weak-empty archived chip cohorts."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from calibrate import HERE,DAYS,SEEDS,ARMS,pred,count,save,footprint_flags


def input_cohorts(data):
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        mask=np.isin(z["day"],DAYS[-3:]);s={k:z[k][mask] for k in ("x","key","day","y")}
    with np.load(data/"native_rd_multiref_transfer/cohort.npz") as z:
        m={k:z[k] for k in ("x","key","day","ships","nonships")}
    with np.load(data/"native_rd_empty_chips/empty.npz") as z:
        use=(z["sea"]=="all_sea_both")&z["represented"]
        e={k:z[k][use] for k in ("view","key","day","flag","score")}
    assert (len(s["y"]),len(m["key"]),len(e["key"]))==(154,133,174)
    key=np.r_[s["key"],m["key"],e["key"]]
    assert len(set(key))==len(key)
    day=np.r_[s["day"],m["day"],e["day"]]
    x=np.concatenate((s["x"],m["x"],e["view"]))
    kinds=np.r_[np.where(s["y"]==1,"single_ship","single_nonship"),
                np.select([(m["ships"]>0)&(m["nonships"]>0),m["ships"]>0],["mixed","only_ships"],default="only_nonships"),
                np.full(len(e["key"]),"weak_empty")]
    y=np.r_[s["y"],(m["ships"]>0).astype(int),np.full(len(e["key"]),-1)]
    flag=footprint_flags(key)[0]["two_dates"]
    assert np.array_equal(flag[-len(e["key"]):],e["flag"])
    with np.load(data/"native_rd_multiref_transfer/predictions.npz") as sc:
        assert np.array_equal(sc["flag"],flag[len(s["y"]):len(s["y"])+len(m["key"])])
    cohort=np.r_[np.full(len(s["y"]),"single"),np.full(len(m["key"]),"multi"),np.full(len(e["key"]),"weak_empty")]
    return x,day,kinds,y,flag,cohort,e["score"]


def metrics(y,called,sel):
    k=sel&(y>=0);weak=sel&(y<0)
    a=count(y[k],called[k],called[weak])
    a.update(known_fn=a["known_positive"]-a["known_tp"],known_tn=a["known_negative"]-a["known_fp"],
             weak_call_rate=a["weak_empty_called"]/a["weak_empty"] if a["weak_empty"] else None)
    return a


def report(y,day,flag,group,kinds,img,combined,only_hist,scores):
    arms={"image_only":img,"history_only":only_hist,"image_and_history":combined}
    out={}
    for d,m in {"pooled":np.ones(len(y),bool),**{d:day==d for d in DAYS[-3:]}}.items():
        rec={}
        for g,sel in {"all":m,"singles":m&(group=="single"),"multiple":m&(group=="multi"),
                      "empty_water":m&(group=="weak_empty"),
                      **{v:m&(kinds==v) for v in ("only_ships","mixed","only_nonships")}}.items():
            a={key:metrics(y,p,sel) for key,p in arms.items()}
            a["prior_info"]=dict(flagged_chips=int((flag&sel).sum()),flagged_known_positive=int(((y==1)&flag&sel).sum()),
                                 prior_rejected_image_calls=int((img&flag&sel).sum()),
                                 history_vetoed_image_true_positive=int((img&flag&(y==1)&sel).sum()))
            known=sel&(y>=0)
            a["known_image_auc"]=float(roc_auc_score(y[known],scores[known])) if len(set(y[known]))==2 else None
            rec[g]=a
        out[d]=rec
    return out


def main(data):
    torch.set_num_threads(2)
    cache=data/HERE.name
    locks=HERE/"calibration.json"
    j=json.loads(locks.read_text())["models"]
    x,day,kinds,y,flag,group,prior_empty=input_cohorts(data)
    rows={};private={}
    for arm in ARMS:
        score=pred(data,arm,x)
        for key,s in [(arm,score.mean(0)),*[(arm+"_"+str(i),v) for i,v in zip(SEEDS,score)]]:
            c=j[key]["image_only"]["cutoff_known_only"]
            ch=j[key]["image_and_history"]["cutoff_known_only"]
            img=s>=c
            combo=(s>=ch)&~flag
            private[key]=s
            rows[key]=report(y,day,flag,group,kinds,img,combo,~flag,s)
            if key=="original":
                weak=group=="weak_empty"
                assert np.max(abs(prior_empty-s[weak]))<1.e-5 and np.array_equal(s[weak]>=c,prior_empty>=c)
                baseline=rows[key]["pooled"]
                for g,expected in (("singles",[(90,41),(102,12),(90,10)]),("multiple",[(70,34),(66,5),(57,5)])):
                    assert [(baseline[g][a]["known_tp"],baseline[g][a]["known_fp"]) for a in ("image_only","history_only","image_and_history")]==expected
    np.savez_compressed(cache/"held_scores.npz",day=day,true_y=y,group=group,kinds=kinds,flag=flag,**private)
    save(HERE/"results.json",dict(rows=rows,calibration_sha256=hashlib.sha256(locks.read_bytes()).hexdigest(),
        held_known_single=154,held_known_multi=133,held_reference_empty_all_water=174,
        weak_empty_true_class=None,full_area_detection_metrics=None))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

