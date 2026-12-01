"""Train from source-only tensors and lock thresholds on focused calibration crops."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"native_rd_crop_classification"),str(HERE.parent/"native_rd_focus_transfer")]
from fit import DAYS,Net,SEEDS,batches,threshold
from focus_inputs import put


def plan(d,y,extd,exty,seed):
    fit=np.isin(d,DAYS[:5])
    full_d=np.r_[d,extd];full_y=np.r_[y,exty]
    orig=batches(fit,seed)
    ers=np.random.default_rng(seed+31117);srs=np.random.default_rng(seed+43219)
    substitute=np.arange(len(full_d))
    expanded=np.empty_like(orig)
    for value in DAYS[:5]:
        for cls in [0,1]:
            u=np.flatnonzero((d==value)&(y==cls))
            w=np.flatnonzero((full_d==value)&(full_y==cls))
            slot=(d[orig]==value)&(y[orig]==cls)
            expanded[slot]=ers.choice(w,size=slot.sum(),replace=True)
            extra=w[w>=len(d)]
            substitute[extra]=srs.choice(u,size=len(extra),replace=True)
    out=dict(single=orig,single_repeated=substitute[expanded],expanded=expanded)
    for ix in out.values():
        assert np.array_equal(full_d[ix],d[orig]) and np.array_equal(full_y[ix],y[orig])
        assert np.isin(full_d[ix],DAYS[:5]).all() and (full_y[ix]>=0).all()
    return out


def run(source,cache,thresholds,summary):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    cal_scores={};cuts={};audit={}
    with np.load(source,allow_pickle=False) as z:
        d,y=z["day"],z["y"];ear=np.isin(d,DAYS[:5]);cal=np.isin(d,DAYS[5:7])
        assert list(map(int,(ear.sum(),cal.sum(),len(z["extra_y"]))))==[298,79,173]
        assert (y[np.isin(d,DAYS[7:])]==-1).all()
        tx=torch.from_numpy(np.concatenate([z["x"],z["extra_x"]])[:,None])
        ty=torch.from_numpy(np.r_[y,z["extra_y"]].astype("f4"))
        w=torch.tensor(float((y[ear]==0).sum()/y[ear].sum()))
        for seed in SEEDS:
            routes=plan(d,y,z["extra_day"],z["extra_y"],seed)
            for label,indices in routes.items():
                name=f"{label}_{seed}";torch.manual_seed(seed)
                net=Net()
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
                for batch in indices:
                    loss=F.binary_cross_entropy_with_logits(net(tx[batch]),ty[batch],pos_weight=w)
                    opt.zero_grad();loss.backward();opt.step()
                net.eval()
                with torch.inference_mode():
                    val=torch.cat([net(a).sigmoid() for a in tx[:len(d)][cal].split(64)]).numpy()
                assert len(val)==79
                cal_scores[name]=val
                torch.save(net.state_dict(), cache/(name+".pt"))
                audit[name]=dict(trained_distinct_images=len(np.unique(indices)),positive_slots=int(ty[indices].sum().item()),
                    negative_slots=int(indices.size-ty[indices].sum().item()),extra_slots=int((indices>=len(d)).sum()))
                print(name,flush=True)
        for label in ["single","single_repeated","expanded"]:
            cal_scores[label]=np.mean([cal_scores[f"{label}_{seed}"].astype("f8") for seed in SEEDS],axis=0)
        for name,sc in cal_scores.items():
            cuts[name]=threshold(y[cal],sc)
        np.savez(cache/"focused_calibration.npz",y=y[cal],**cal_scores)
    put(summary,dict(source_domain="focused complex VH power, mean 8x8",seeds=list(SEEDS),
        steps=120,batch=32,fit_input_rows=471,source_threshold_rows=79,exposures=audit))
    put(thresholds,dict(domain="focused SAR only",rules="max balanced accuracy; highest cut among ties",cuts=cuts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["source","cache","thresholds","summary"]:p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.source,a.cache,a.thresholds,a.summary)
