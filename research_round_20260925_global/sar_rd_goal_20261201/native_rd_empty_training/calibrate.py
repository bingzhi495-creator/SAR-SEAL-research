"""Lock target recall thresholds on focused calibration views, with weak-empty admissions kept separate."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from train import HERE,DAYS,SEEDS,ARMS,Net,empty_views,save

sys.path.insert(0,str(HERE.parent/"historical_site_replay"))
from footprints import footprint_flags


def pred(data,arm,x):
    cache=data/HERE.name
    tensor=torch.from_numpy(np.ascontiguousarray(x)[:,None])
    out=[]
    with torch.inference_mode():
        for s in SEEDS:
            model=Net()
            model.load_state_dict(torch.load(cache/f"{arm}_{s}.pt",map_location="cpu",weights_only=True))
            model.eval()
            out.append(torch.cat([model(a).sigmoid() for a in tensor.split(64)]).numpy().astype("f8"))
    return np.array(out)


def count(y,p,w):
    result=dict(known_positive=int((y==1).sum()),known_negative=int((y==0).sum()),
                known_tp=int(((y==1)&p).sum()),known_fp=int(((y==0)&p).sum()),
                weak_empty=len(w),weak_empty_called=int(w.sum()))
    tp,fp=result["known_tp"],result["known_fp"]
    result.update(known_positive_recall=tp/result["known_positive"] if result["known_positive"] else None,
                  known_identity_precision=tp/(tp+fp) if tp+fp else None,
                  calls_with_known_ship_fraction=tp/(tp+fp+w.sum()) if tp+fp+w.sum() else None)
    return result


def locks(y,score,allow,wscore,wallow):
    needed=(4*int(y.sum())+4)//5
    positive=np.sort(score[(y==1)&allow])[::-1]
    if len(positive)<needed:return None
    cutoff=float(positive[needed-1])
    assert needed==58 and np.count_nonzero((score>=cutoff)&(y==1)&allow)>=needed
    # Re-enumerate joint thresholds in the union; weak-empty windows never enter the known-ship denominator.
    all_obs=np.unique(np.r_[score[allow],wscore[wallow]])[::-1]
    both=next(float(t) for t in all_obs if ((score>=t)&(y==1)&allow).sum()>=needed)
    assert cutoff==both
    p=(score>=cutoff)&allow;weak=(wscore>=cutoff)&wallow
    return dict(cutoff_known_only=cutoff,cutoff_including_weak=both,
        known_only=count(y,p,np.array([],bool)),with_weak=count(y,p,weak))


def main(data):
    torch.set_num_threads(2)
    cache=data/HERE.name
    with np.load(data/"native_rd_bag_sar_transfer/derived/source.npz") as z:
        cal=np.isin(z["day"],DAYS[5:7])
        y,day,key,x=(z[k][cal] for k in ("y","day","key","x"))
    assert len(y)==79 and y.sum()==72
    ex,ed,ek,sw,ef,ec=empty_views(data)
    ex,ed,ek=ex[ec],ed[ec],ek[ec]
    assert len(ex)>0
    all_flag=footprint_flags(np.r_[key,ek])[0]["two_dates"]
    flag,eflag=all_flag[:len(y)],all_flag[len(y):]
    scored={};rows={}
    allviews=np.concatenate((x,ex))
    for arm in ARMS:
        all_sc=pred(data,arm,allviews)
        for label,s in [(arm,all_sc.mean(0)),*[(arm+"_"+str(seed),q) for seed,q in zip(SEEDS,all_sc)]]:
            sc,es=s[:len(y)],s[len(y):]
            scored[label]=s
            rows[label]={"image_only":locks(y,sc,np.ones(len(y),bool),es,np.ones(len(es),bool)),
                         "image_and_history":locks(y,sc,~flag,es,~eflag)}
    cutoff=rows["original"]["image_only"]["cutoff_known_only"]
    prev=json.loads((HERE.parent/"historical_site_replay/crop_calibration.json").read_text())
    assert cutoff==prev["models"]["focused_expanded_uniform"]["image"]["locks"]["recall80"]
    audit={d:dict(known_ship=int(y[day==d].sum()),known_nonship=int((y[day==d]==0).sum()),
                       weak_empty=int((ed==d).sum()),weak_flagged=int((eflag&(ed==d)).sum())) for d in DAYS[5:7]}
    np.savez_compressed(cache/"cal_scores.npz",day=np.r_[day,ed],known_y=y,flags=all_flag,**scored)
    save(HERE/"calibration.json",dict(source_only=True,known_positive_target=58,by_date=audit,models=rows))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

