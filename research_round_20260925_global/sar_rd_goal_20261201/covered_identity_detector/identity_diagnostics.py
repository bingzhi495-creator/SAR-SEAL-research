"""Post-hoc diagnostics of July identity separation and the per-batch supervision weights."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from covered import HERE,LEGACY,EARLY,SEEDS,STOPS,get,put,allocation,load,split,adapt,shuffle_labels
from identity_data import retained,scan
from conditional import stats

def effective(data):
    ids=[]
    for day in EARLY:
        with np.load(data/LEGACY.name/(day+"_targets.npz")) as f:ids.append(f["identity"])
    truth=np.concatenate(ids)
    result={}
    for seed in SEEDS:
        sched=allocation(ids,seed)
        mixed,_=shuffle_labels(truth,sched,len(ids[0]),seed)
        out={}
        for arm,labels in (("true",truth),("shuffled",mixed)):
            counts=np.stack([(labels==k).sum((1,2)) for k in (0,1)],axis=-1)
            for step in STOPS:
                per_step=counts[sched[:step]].sum(axis=1)
                valid=per_step.sum(axis=1)>0
                proportions=per_step[valid,1]/per_step[valid].sum(axis=1)
                out[f"{arm}_{step}"]=dict(identity_supervised_batches=int(valid.sum()),
                    mean_ship_share_of_identity_loss_coefficients=float(proportions.mean()),
                    raw_ship_share=float(per_step[:,1].sum()/per_step.sum()),
                    all_ship_batches=int((proportions==1).sum()),all_nonship_batches=int((proportions==0).sum()))
        result[seed]=out
    return result

def main(data):
    scan.geolibs()
    torch.set_num_threads(2)
    net={(step,arm,seed):load(data,arm,seed,step,"cpu") for step in STOPS for arm in ("true","shuffled") for seed in SEEDS}
    rows=defaultdict(list)
    for day in EARLY:
        _,entries,_,_=adapt.read_truth(day,data)
        src=data/"dense_polar_channels"/day
        anchors=retained(entries,src)
        by_tile=defaultdict(list)
        for kind,p,r,c in anchors:
            if kind in ("ship","nonship") and adapt.inside(r,c):
                by_tile[adapt.tile_name(r,c)].append((r,c,kind,split(day,r,c)))
        for key,positions in by_tile.items():
            with np.load(src/key) as z,torch.inference_mode():
                r0,c0=z["offset"]
                x=torch.from_numpy(np.stack([z["vh"],z["vv"]])[None])
                for step in STOPS:
                    for arm in ("true","shuffled"):
                        pred=torch.stack([net[step,arm,seed](x)[1][0,0] for seed in SEEDS]).mean(0)
                        for r,c,kind,grp in positions:
                            rows[grp,step,arm].append((kind,float(pred[r-r0,c-c0])))
    out={}
    for (grp,step,arm),table in rows.items():
        pred=np.array([q[1] for q in table])
        y=np.array([q[0]=="ship" for q in table])
        if grp=="train":assert int(y.sum())==153 and len(y)==317
        r=stats(table)
        r.update(ship_scored_nonnegative=int(((pred>=0)&y).sum()),nonship_scored_nonnegative=int(((pred>=0)&~y).sum()))
        out[f"{grp}_{step}_{arm}"]=r
    put(HERE/"identity_diagnostics.json",dict(status="posthoc; models and thresholds unchanged",
            july_at_reference_cells=out,per_batch_weights=effective(data)))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);main(p.parse_args().data)

