"""Resample DEV image source prefixes for a paired COCO segmentation AP analysis.

Use fixed detections, COCO matching, stable tie order and an integer weight for
each source. Repeated identical detections are consecutive in the stable order.
The precision envelope only needs endpoints of positive-weight TP blocks.
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from copy import deepcopy
import argparse
import json
import sys
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rfdetr_geofield_20261221/real"))
from metrics import ground_truth, require


def convert(path,gt,groups):
    blocks=[json.loads(x) for x in path.read_bytes().splitlines()]
    require(len(blocks)==705 and set(groups)=={b["image_id"] for b in blocks},"DEV roster")
    rows=[dict(image_id=d["image_id"],category_id=d["category_id"],score=d["score"],
            segmentation=d["segmentation"]) for b in blocks for d in b["coco"]]
    require(all(len(b["coco"])<=100 and all(d["image_id"]==b["image_id"] for d in b["coco"])
                for b in blocks),"Image identity or detection cap")
    with redirect_stdout(StringIO()):
        db=COCO()
        db.dataset=deepcopy(gt)
        db.createIndex()
        ev=COCOeval(db,db.loadRes(rows),"segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    pieces=[d for d in ev.evalImgs if d is not None and d["aRng"]==ev.params.areaRng[0]]
    scores=np.concatenate([d["dtScores"] for d in pieces])
    order=np.argsort(-scores,kind="stable")
    refs=np.concatenate([np.full(len(d["dtScores"]),groups[d["image_id"]],np.int32)
                         for d in pieces])[order]
    ignore=np.concatenate([d["dtIgnore"] for d in pieces],axis=1)[:,order]
    hits=np.concatenate([d["dtMatches"]>0 for d in pieces],axis=1)[:,order]
    require(not ignore.any() and not any(any(d["gtIgnore"]) for d in pieces),"Ignored samples")
    return hits,refs,ev.stats[[0,1,2]]*100


def ap(path,gt,groups,weights,den):
    hits,refs,check=convert(path,gt,groups)
    curves=[]
    for j in range(10):
        # For each TP, precompute per-source counts through its global rank.
        pos=np.flatnonzero(hits[j])
        if not len(pos):
            curves.append(np.zeros(len(weights)))
            continue
        cuts=np.r_[-1,pos[:-1]]+1
        source=refs[:pos[-1]+1]
        inventory=np.zeros((len(pos),weights.shape[1]),np.float64)
        np.add.at(inventory,(np.repeat(np.arange(len(pos)),pos-cuts+1),source),1)
        total=(weights@inventory.cumsum(0).T)
        keep=weights[:,refs[pos]]
        true=keep.cumsum(1)
        pr=np.divide(true,total,out=np.zeros_like(total),where=keep>0)
        env=np.maximum.accumulate(pr[:,::-1],axis=1)[:,::-1]
        rec=true/den[:,None]
        grid=np.linspace(0,1,101)
        scores=[]
        for r,p in zip(rec,env):
            idx=np.searchsorted(r,grid,side="left")
            scores.append(p[idx[idx<len(p)]].sum()/101)
        curves.append(np.array(scores)*100)
    vals=np.stack([np.mean(curves,axis=0),curves[0],curves[5]],1)
    require(np.allclose(vals[0],check,rtol=0,atol=1e-9),f"COCO mismatch {vals[0]} {check}")
    print(path.parent.name,check,flush=True)
    return vals


def main(a):
    gt,groups=ground_truth(a.root,"dev")
    n=len(set(groups.values()))
    rng=np.random.default_rng(20261222)
    w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=a.draws)])
    den=w@np.bincount([groups[d["image_id"]] for d in gt["annotations"]],minlength=n)
    assert (den>0).all()
    report=dict(images=len(groups),annotations=len(gt["annotations"]),groups=n,draws=a.draws,
                seed=20261222,difference={},fixed_score={})
    diffs=[]
    for key,base,tuned in a.compare:
        x,y=(ap(Path(path),gt,groups,w,den) for path in (base,tuned))
        d=y-x
        report["fixed_score"][key]=[x[0].tolist(),y[0].tolist()]
        diffs.append(d)
        report["difference"][key]=d
    if len(diffs)>1:
        report["difference"]["paired_mean"]=np.mean(diffs,axis=0)
    for k,d in report["difference"].items():
        report["difference"][k]={m:dict(delta=d[0,j],p025=float(np.quantile(d[1:,j],.025)),
            p975=float(np.quantile(d[1:,j],.975))) for j,m in enumerate(("AP","AP50","AP75"))}
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print(report["difference"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--compare",nargs=3,action="append",required=True,metavar=("NAME","BEFORE","AFTER"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--draws",type=int,default=1000)
    main(p.parse_args())
