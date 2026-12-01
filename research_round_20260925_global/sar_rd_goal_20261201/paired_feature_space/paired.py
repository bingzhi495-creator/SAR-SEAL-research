"""Pair independent, fully observed patches from two physical views without vessel labels."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"ossdd_dense_detector"))

def extract(folder,cache,day):
    import torch
    from dense import load_models
    roster=json.loads((folder/"grid.json").read_text())["files"]
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    models=load_models(cache,device)
    views={k:defaultdict(list) for k in ("rd","focused")}
    tiles=[]
    leftovers=0
    for tile,name in enumerate(roster):
        with np.load(folder/name,allow_pickle=False) as z:
            mask=z["domain"]
            sr,sc,h,w=z["core"]
            r0,c0=z["offset"]
            points=[]
            for r in range(sr+(17-sr-r0)%32,sr+h,32):
                for c in range(sc+(29-sc-c0)%32,sc+w,32):
                    if r>=26 and c>=26 and r+26<=mask.shape[0] and c+26<=mask.shape[1] and mask[r-26:r+26,c-26:c+26].all():
                        token=f"RD-paired-space-v1|{day}|{r0+r}|{c0+c}".encode()
                        points.append((hashlib.sha256(token).digest(),r,c))
            points.sort()
            leftovers+=len(points)%16
            points=points[:len(points)//16*16]
            if not points:
                continue
            tiles.extend([tile]*(len(points)//16))
            for view in views:
                img=z[view]
                chips=np.stack([img[r-16:r+16,c-16:c+16] for _,r,c in points])
                stats=[]
                for lo,hi in ((12,20),(8,24)):
                    q=chips[:,lo:hi,lo:hi].reshape(len(chips),-1)
                    stats.extend([q.mean(1),q.std(1),np.quantile(q,.9,axis=1),q.max(1)])
                views[view]["brightness"].append(np.column_stack(stats))
                with torch.no_grad():
                    batch=torch.as_tensor(chips[:,None],device=device)
                    for arm,nets in models.items():
                        features=[]
                        for net in nets:
                            field=net.net[:-1](batch)
                            for lo,hi in ((12,20),(8,24)):
                                center=field[:,:,lo:hi,lo:hi]
                                features.extend([center.mean((2,3)),torch.amax(center,(2,3))])
                        views[view][arm].append(torch.cat(features,dim=1).cpu().numpy())
    values={v+"_"+k:np.concatenate(a).astype("f8") for v,tbl in views.items() for k,a in tbl.items()}
    assert all(len(a)==16*len(tiles) for a in values.values())
    return values,dict(groups=len(tiles),retained_positions=len(tiles)*16,contributing_tiles=len(set(tiles)),
                       grid_positions_discarded_from_incomplete_groups=leftovers)

def normalize_rows(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def ranking(x,y):
    x,y=normalize_rows(x.reshape(-1,16,x.shape[-1])),normalize_rows(y.reshape(-1,16,y.shape[-1]))
    similarity=x@np.swapaxes(y,1,2)
    correct=np.diagonal(similarity,axis1=1,axis2=2)
    # Fractional tied ranks avoid rewarding the enumeration order of equal distances.
    ties=np.isclose(similarity,correct[:,:,None],atol=1e-12,rtol=0)
    greater=(similarity>correct[:,:,None])&~ties
    rank=greater.sum(2)+1+(ties.sum(2)-1)/2
    return dict(top1=float((rank<=1).mean()),top3=float((rank<=3).mean()),mrr=float((1/rank).mean()),
                mean_rank=float(rank.mean()),queries=rank.size)

def fit_map(x,y):
    penalty=.1*len(x)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1])*penalty,x.T@y)

def main(data,stage):
    cache=data/"ossdd_dense_detector"
    storage=data/"paired_feature_space"
    storage.mkdir(exist_ok=True)
    if stage=="extract":
        for day in ("20200719","20200724"):
            vals,info=extract(cache/day,cache,day)
            np.savez(storage/(day+".npz"),**vals)
            (storage/(day+".json")).write_text(json.dumps(info),encoding="utf8")
        return
    def load_day(day):
        with np.load(storage/(day+".npz"),allow_pickle=False) as f:
            values={k:f[k] for k in f.files}
        return values,json.loads((storage/(day+".json")).read_text(encoding="utf8"))
    earlier,sa=load_day("20200719")
    later,sb=load_day("20200724")
    results={}
    for arm in ("position","shift","brightness"):
        keys=[k+"_"+arm for k in ("rd","focused")]
        train=[]
        test=[]
        for k in keys:
            a,b=earlier[k],later[k]
            mu,sd=a.mean(0),np.maximum(a.std(0),1e-4)
            train.append((a-mu)/sd)
            test.append((b-mu)/sd)
        x,y=train
        fixed=fit_map(x,y)
        wrong_y=np.roll(y.reshape(-1,16,y.shape[1]),1,axis=1).reshape(y.shape)
        wrong=fit_map(x,wrong_y)
        rd,focused=test
        wrong_focus=np.roll(focused.reshape(-1,16,focused.shape[1]),1,axis=1).reshape(focused.shape)
        results[arm]=dict(dimension=x.shape[1],direct=ranking(rd,focused),paired_ridge=ranking(rd@fixed,focused),
                          wrong_early_ridge=ranking(rd@wrong,focused),wrong_late_pair=ranking(rd@fixed,wrong_focus))
    out=dict(early=sa,later=sb,random_expectation=dict(top1=1/16,top3=3/16,mrr=sum(1/i for i in range(1,17))/16),
             results=results)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(out))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("extract","score"))
    p.add_argument("data",type=Path)
    args=p.parse_args()
    main(args.data,args.stage)

