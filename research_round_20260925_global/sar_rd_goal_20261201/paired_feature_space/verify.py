"""Independently check top-1 ranks and resample whole source-grid blocks on the replay day."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def main(data):
    f=data/"paired_feature_space"
    scope=data/"ossdd_dense_detector/20200724"
    numbers=json.loads((HERE/"results.json").read_text())
    tile_ids=[]
    for k,name in enumerate(json.loads((scope/"grid.json").read_text())["files"]):
        with np.load(scope/name,allow_pickle=False) as z:
            sr,sc,h,w=z["core"]
            r0,c0=z["offset"]
            domain=z["domain"]
            count=0
            for row in np.flatnonzero((np.arange(h)+sr+r0)%32==17)+sr:
                for col in np.flatnonzero((np.arange(w)+sc+c0)%32==29)+sc:
                    patch=domain[max(0,row-26):row+26,max(0,col-26):col+26]
                    count+=int(patch.shape==(52,52) and patch.sum()==52*52)
            tile_ids.extend([k]*(count//16*16))
    tids=np.array(tile_ids)
    unique=np.unique(tids)
    assert len(tids)==1360 and len(unique)==57
    rng=np.random.default_rng(619)
    sampling=rng.integers(0,len(unique),size=(2000,len(unique)))
    with np.load(f/"20200719.npz",allow_pickle=False) as early,np.load(f/"20200724.npz",allow_pickle=False) as late:
        top={}
        for arm in ("position","brightness","shift"):
            vectors=[]
            for view in ("rd","focused"):
                key=view+"_"+arm
                mu,sd=early[key].mean(0),np.maximum(early[key].std(0),.0001)
                a=(late[key]-mu)/sd
                vectors.append(a/np.maximum(np.sqrt((a*a).sum(1))[:,None],1e-12))
            a,b=vectors
            hits=[]
            for i,v in enumerate(a):
                start=(i//16)*16
                distances=np.einsum("jk,k->j",b[start:start+16],v)
                assert (np.abs(distances-distances.max())<1e-12).sum()==1
                hits.append(int(np.argmax(distances)==i%16))
            top[arm]=np.array(hits)
            assert abs(top[arm].mean()-numbers["results"][arm]["direct"]["top1"])<1e-12
    sizes=np.array([(tids==g).sum() for g in unique])
    out={}
    for arm in ("brightness","shift"):
        paired=top["position"]-top[arm]
        sums=np.array([paired[tids==i].sum() for i in unique])
        dist=sums[sampling].sum(1)/sizes[sampling].sum(1)
        out[arm]=dict(delta=float(paired.mean()),tile_bootstrap_95=np.quantile(dist,[.025,.975]).tolist())
    check=dict(independent_top1_counts={k:int(a.sum()) for k,a in top.items()},groups=len(tids)//16,
               spatial_blocks=len(unique),resamples=2000,conditional_difference=out)
    (HERE/"verification.json").write_text(json.dumps(check,indent=2)+"\n")
    print(json.dumps(check))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    main(parser.parse_args().data)

