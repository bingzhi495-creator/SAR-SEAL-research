"""Prepare paired July calibration windows, then inspect learned orientation on an isolated split."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
from train_scan import EARLY,SEEDS,C,adapt,get,put,model,scan,split

def prepare(data):
    scan.geolibs()
    admission={}
    for day in EARLY:
        src=data/"dense_polar_channels"/day
        old=data/"ossdd_dense_detector"/day
        _,refs,_,_=adapt.read_truth(day,data)
        by_tile=defaultdict(list)
        for role,_,r,c in refs:
            by_tile[adapt.tile_name(r,c)].append((role,r,c))
        counts=Counter();inputs=[];teachers=[]
        for name in get(src/"grid.json")["files"]:
            with np.load(src/name) as dual,np.load(old/name) as single:
                ro,co=dual["offset"];sr,sc,h,w=dual["core"]
                r,c=ro+sr,co+sc
                if split(day,r,c)!="cal":
                    continue
                assert np.array_equal(dual["offset"],single["offset"]) and np.array_equal(dual["core"],single["core"])
                area=np.s_[sr:sr+h,sc:sc+w]
                yy,xx=np.ogrid[r:r+h,c:c+w]
                valid=dual["domain"][area]&adapt.inside(yy,xx)
                unknown=np.zeros((h,w),bool);ship=unknown.copy();marked=np.zeros((h,w),bool)
                for role,rr,cc in by_tile[name]:
                    a,b=rr-r,cc-c
                    if role=="ship":
                        ship[a,b]=True
                    if role=="uncertain":
                        unknown[a,b]=True
                    elif valid[a,b]:
                        marked[a,b]=True
                known=valid&((adapt.around(unknown)>10)|ship)
                # Exactly the same definition as the training identity stencil.
                marked&=known
                x=np.stack((dual["vh"],dual["vv"]))
                focus=single["focused"]
                for a,b in zip(*np.nonzero(ship&known)):
                    counts["ships"]+=1
                    local_r,local_c=a%128,b%128
                    if min(local_r,local_c)<12 or max(local_r,local_c)>115 or a+12>=h or b+12>=w:
                        counts["patch_edge"]+=1
                        continue
                    window=np.s_[a-12:a+13,b-12:b+13]
                    if not known[window].all():
                        counts["partial_support"]+=1
                        continue
                    if marked[window].sum()!=1:
                        counts["additional_object"]+=1
                        continue
                    ar,ac=sr+a,sc+b
                    features=x[:,ar-12-C:ar+13+C,ac-12-C:ac+13+C]
                    signals=focus[ar-12:ar+13,ac-12:ac+13]
                    assert features.shape==(2,25+2*C,25+2*C) and signals.shape==(25,25)
                    inputs.append(features);teachers.append(signals)
                    counts["eligible"]+=1
        assert counts["ships"]==get(HERE.parent/"dense_polar_channels/admission.json")[day]["roles"]["cal"]["ship"]
        np.savez_compressed(data/HERE.name/f"readout_{day}.npz",inputs=np.stack(inputs),teachers=np.stack(teachers))
        admission[day]=dict(counts)
    put(HERE/"readout_admission.json",admission)

def evaluate(data):
    import torch
    from train_rank import ARMS,LEFT,RIGHT,GROUP,RADII
    adapt.gpu_setup()
    def patchmean(arr):
        cells=arr.reshape(-1,5,5,5,5).transpose(0,1,3,2,4).reshape(-1,25,25)
        return np.sort(cells.astype(float),axis=2)[:,:,-5:].mean(2)
    combined=defaultdict(list);perday={}
    for day in EARLY:
        with np.load(data/HERE.name/f"readout_{day}.npz") as f:
            x=torch.from_numpy(f["inputs"]).cuda()
            t=patchmean(f["teachers"])
        pref=np.sign(t[:,LEFT]-t[:,RIGHT])
        summary={}
        for arm in ARMS:
            values=[]
            for seed in SEEDS:
                with torch.no_grad():
                    _,m=model(data,seed,torch)
                    m.load_state_dict(torch.load(data/HERE.name/f"{arm}_{seed}.pt",map_location="cpu"))
                    values.append(m.cuda().eval()(x)[:,0,C:-C,C:-C])
            z=patchmean(torch.stack(values).mean(0).detach().cpu().numpy())
            dif=z[:,LEFT]-z[:,RIGHT]
            measurements=[]
            for sg,de in zip(pref,dif):
                signs=[];loss=[]
                for idx in range(len(RADII)):
                    mask=(GROUP==idx)&(sg!=0)
                    if mask.any():
                        margins=sg[mask]*de[mask]
                        signs.append(np.mean((margins>0).astype(float)+.5*(margins==0)))
                        loss.append(np.logaddexp(0,-margins).mean())
                if signs:
                    measurements.append([np.mean(signs),np.mean(loss)])
            meas=np.asarray(measurements)
            summary[arm]=dict(ships=len(meas),direction_agreement=float(meas[:,0].mean()),
                              mean_signed_softplus=float(meas[:,1].mean()))
            combined[arm].extend(measurements)
        perday[day]=summary
    pooled={}
    for arm,rows in combined.items():
        m=np.asarray(rows)
        pooled[arm]=dict(ships=len(rows),direction_agreement=float(m[:,0].mean()),mean_signed_softplus=float(m[:,1].mean()))
    put(HERE/"readout.json",dict(on_july_isolated_calibration_blocks=True,by_date=perday,pooled=pooled))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","evaluate"))
    parser.add_argument("data",type=Path)
    a=parser.parse_args()
    (prepare if a.stage=="prepare" else evaluate)(a.data)

