"""Fixed focused-SAR models and prior-only footprint rules on entirely new held-date multi-object chips."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np
import torch
from admit import HERE,DATES,read,save

sys.path.insert(0,str(HERE.parent/"historical_site_replay"))
from footprints import footprint_flags
from predict_crop import load_model,scores

LOCK=.41456925868988037


def confusion(y,pred,m):
    a=y[m];p=pred[m]
    tp=int((a&p).sum());fp=int((~a&p).sum());tn=int((~a&~p).sum());fn=int((a&~p).sum())
    return dict(bags=len(a),positive_bags=int(a.sum()),negative_bags=int((~a).sum()),tp=tp,fp=fp,
                fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                specificity=tn/(tn+fp) if tn+fp else None)


def report(day,npos,nneg,flag,score):
    y=npos>0
    image=score>=LOCK
    hist=~flag;combined=image&hist
    arms=dict(image_only=image,history_only=hist,image_and_history=combined)
    composition=dict(all=np.ones(len(day),bool),ship_only=(npos>0)&(nneg==0),mixed=(npos>0)&(nneg>0),
                     nonship_only=(npos==0)&(nneg>0))
    coverage=dict(all=np.ones(len(day),bool),flagged_footprint=flag,unflagged_footprint=~flag)
    out={}
    for name,t in {"pooled":np.ones(len(day),bool),**{d:day==d for d in DATES}}.items():
        row={}
        for kind,z in composition.items():
            rec={}
            for scope,h in coverage.items():
                m=t&z&h
                rec[scope]=dict(reference_ship_events=int(npos[m].sum()),reference_nonship_events=int(nneg[m].sum()),
                        arms={key:confusion(y,p,m) for key,p in arms.items()},
                        image_positive_bags_lost_to_filter=int((m&image&flag&y).sum()),
                        image_false_positives_removed_by_filter=int((m&image&flag&~y).sum()))
            row[kind]=rec
        out[name]=row
    return out


def main(data):
    torch.set_num_threads(2)
    cache=data/HERE.name
    weights=data/"native_rd_bag_sar_transfer/derived"
    lockfile=read(HERE.parent/"historical_site_replay/crop_calibration.json")["models"]["focused_expanded_uniform"]
    assert all(lockfile[k]["locks"]["recall80"]==LOCK for k in ("image","with_footprint"))
    nets,_=load_model(weights,"expanded")
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        day=z["day"];sel=np.isin(day,DATES);old_key,old_y,old_x=z["key"][sel],z["y"][sel],z["x"][sel]
        cal=np.isin(day,("20200706","20200719"));cal_y=z["y"][cal].astype(bool);cal_keys=z["key"][cal]
    with np.load(weights/"source.npz") as sf:
        cal_sc=scores(nets,sf["x"][cal])
    calflag=footprint_flags(cal_keys)[0]["two_dates"]
    cut=float(np.sort(cal_sc[cal_y&~calflag])[::-1][int(np.ceil(.8*cal_y.sum()))-1])
    assert cut==LOCK
    ref=read(HERE.parent/"historical_site_replay/crop_workpoints.json")["locks_results"]["focused_expanded_uniform"]["with_footprint"]["recall80"]
    olds=scores(nets,old_x);flagold=footprint_flags(old_key)[0]["two_dates"]
    with np.load(weights/"held_scores.npz") as prev:
        err=float(np.max(abs(olds-prev["rd_expanded"])))
        assert err<3.e-5 and np.array_equal(olds>=LOCK,prev["rd_expanded"]>=LOCK)
    check=report(day[sel],old_y,1-old_y,flagold,olds)
    sanity=check["pooled"]["all"]["all"]["arms"]
    assert [(v["tp"],v["fp"]) for v in sanity.values()]==[(90,41),(102,12),(90,10)]
    for s in ("pooled",*DATES):
        prev=ref["all" if s=="pooled" else s]
        now=check[s]["all"]["all"]["arms"]["image_and_history"]
        assert (prev["tp"],prev["fp"])==(now["tp"],now["fp"])
    with np.load(cache/"cohort.npz") as z:
        keys,day,ships,nonships,v=(z[k] for k in ("key","day","ships","nonships","x"))
    assert set(keys).isdisjoint(old_key)
    if len(v):
        pred=scores(nets,v);flagset,inventory=footprint_flags(keys);flag=flagset["two_dates"]
    else:
        pred=np.empty(0,"f8");flag=np.empty(0,bool);inventory={"events":2057}
    np.savez_compressed(cache/"predictions.npz",scores=pred,flag=flag)
    res=report(day,ships,nonships,flag,pred)
    save(HERE/"results.json",dict(frozen_focus_model="three existing expanded seeds 23,47,89",
        cutoff=cut,early_historical_records=inventory["events"],old_singleton_replay=sanity,
        old_singleton_max_abs_score_difference=err,development_dates=tuple(DATES),
        new_multireference_windows_only=True,results=res))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

