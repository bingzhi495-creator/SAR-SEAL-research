"""Re-read 7x7 native windows and check measured descriptors, ties and polarization rotation."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
GRID=np.column_stack(np.where(np.ones((7,7),bool)))-3

def shapefeat(a,b):
    a=a.ravel();b=b.ravel()
    ranks=np.stack([rankdata(a),rankdata(b)])
    rho=0. if np.any(ranks.std(axis=1)==0) else np.corrcoef(*ranks)[1,0]
    def mass(x,n):
        values,counts=np.unique(x,return_counts=True)
        label=np.zeros(x.shape)
        for v,n0 in zip(values[::-1],counts[::-1]):
            label[x==v]=min(n,n0)/n0
            n=max(0,n-n0)
        return label
    ah,bh=mass(a,5),mass(b,5);a2,b2=mass(a,13),mass(b,13)
    overlap=sum(min(x,y) for x,y in zip(ah,bh))/5
    center1=np.average(GRID,weights=a2,axis=0);center2=np.average(GRID,weights=b2,axis=0)
    dif=b-a
    return np.array([rho,overlap,20*np.linalg.norm(center1-center2),np.median(abs(dif-np.median(dif)))])

def check(data):
    examples=0;peak_error=np.zeros(12);representation_choice=np.zeros(4)
    for day in ("20200719","20200724","20200824","20200910"):
        old=day in ("20200719","20200724")
        if old:
            stage=ROOT/("combined_rd_models" if day=="20200719" else "teacher_direct_rd")/"private"/day/"raw"
            raw=[np.load(stage/f"{k}_dB.npy",mmap_mode="r") for k in ("VH","VV")]
        else:
            raw=[np.load(data/"dense_later_replay"/day/"cells10.npy",mmap_mode="r"),
                 np.load(data/"dense_polar_channels"/day/"vv10.npy",mmap_mode="r")]
        with np.load(data/HERE.name/f"features_{day}.npz") as f:
            ok=np.flatnonzero(f["full_valid"])
            rows=ok[np.linspace(0,len(ok)-1,12,dtype=int)]
            target=f["full_features"][rows]
            locations=f["full_calls"][rows,1:].astype(int)
        for (r,c),published in zip(locations,target):
            y,x=2*np.array([r,c])-6
            vals=[];common=[];extra=[]
            for j,src in enumerate(raw):
                window=src[y:y+14,x:x+14].astype(float)
                if not old:
                    window=window[:,:,1] if j==0 else window-2048
                p=10.**(window/10.)
                four=p[::2,::2]+p[::2,1::2]+p[1::2,::2]+p[1::2,1::2]
                v=10.*np.log10(four/4.);vals.append(v)
                q=np.percentile(v,[10,25,50,75,90])
                common.extend((q[2],q[4],q[3]-q[1],v.max()))
                extra.extend((q[0],v.mean()))
            a,b=vals
            shape=shapefeat(a,b)
            reference=np.stack([np.r_[common,extra],np.r_[common,shape],np.r_[common,shapefeat(a,np.rot90(b))]])
            peak_error=np.maximum(peak_error,abs(reference-published).max(0))
            representation_choice=np.maximum(representation_choice,abs(shapefeat(np.round(a,8),np.round(b,8))-shape))
            examples+=1
    assert peak_error.max()<1e-7,peak_error
    (HERE/"signal_verification.json").write_text(json.dumps(dict(measured_windows=examples,
        maximum_error_per_feature=peak_error.tolist(),
        sensitivity_max_shape_feature_change_for_db_rounded_to_8_decimals=representation_choice.tolist(),
        alternative_rank_tie_mass_and_rotation_verified=True),indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);check(p.parse_args().data)

