"""Read identity logits at independently given reference cells without conditioning on a detector hit."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from identity_data import HERE,ROOT,LATER,SEEDS,adapt,get,put,scan
from network import load_trained
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import reference_sets
from grid import common


def stats(items):
    labels=np.asarray([k=="ship" for k,_ in items])
    scores=[s for _,s in items]
    return dict(roles=Counter(k for k,_ in items),auroc=float(roc_auc_score(labels,scores)) if len(np.unique(labels))==2 else None,
          ap=float(average_precision_score(labels,scores)) if len(np.unique(labels))==2 else None,
          constant_score_ap=float(labels.mean()) if len(labels) else None)


def main(data):
    scan.geolibs()
    torch.set_num_threads(2)
    nets={(a,s):load_trained(data,a,s,device="cpu") for a in ("true","shuffled") for s in SEEDS}
    combined=defaultdict(list)
    dates={}
    for day in LATER:
        scopes,aff,_=reference_sets(day,data)
        selected,_=scopes["full_supported"]
        sub,_=scopes["external_supported"]
        subpoints={(k,tuple(p)) for k,p in sub}
        forward=common(day)[-2]
        grouped=defaultdict(list)
        for role,p in selected:
            if role not in ("ship","nonship"):continue
            a,b,c=p
            lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
            col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
            grouped[adapt.tile_name(row,col)].append((row,col,role,(role,tuple(p)) in subpoints))
        rows=defaultdict(list)
        for name,events in grouped.items():
            with np.load(data/"dense_polar_channels"/day/name) as tile,torch.inference_mode():
                ro,co=tile["offset"]
                x=torch.from_numpy(np.stack([tile[k] for k in ("vh","vv")])[None])
                fields={f"{arm}_{s}":net(x)[1][0,0] for (arm,s),net in nets.items()}
                for arm in ("true","shuffled"):
                    fields[arm]=torch.stack([fields[f"{arm}_{s}"] for s in SEEDS]).mean(0)
                for r,c,k,inside in events:
                    assert tile["domain"][r-ro,c-co]
                    for label,field in fields.items():
                        item=(k,float(field[r-ro,c-co]))
                        rows["full_supported",label].append(item)
                        if inside:rows["external_supported",label].append(item)
        for key,values in rows.items():combined[key].extend(values)
        dates[day]={scope:{k:stats(values) for (s,k),values in rows.items() if s==scope}
                    for scope in ("full_supported","external_supported")}
        for scope,v in dates[day].items():
            expect=Counter(k for k,_ in scopes[scope][0] if k in ("ship","nonship"))
            assert all(item["roles"]==expect for item in v.values())
        print(day,flush=True)
    pooled={scope:{k:stats(values) for (s,k),values in combined.items() if s==scope}
                    for scope in ("full_supported","external_supported")}
    put(HERE/"conditional_identity.json",dict(dates=dates,pooled=pooled,
        score="ship identity logit at exact known reference cell; mean logits for two-seed ensemble",
        dependency="requires a supplied known-object centre"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
