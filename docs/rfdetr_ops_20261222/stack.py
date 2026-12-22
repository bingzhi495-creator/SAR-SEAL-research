"""Combine the detector-side quality outputs and the frozen four-regressor readout.
The original candidate IDs, boxes and masks stay fixed.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rank_export as saved
from rank_export import argparse, json, np, sha256, require, read, OUTPUT, STOCK
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy


def run(task):
    root,work,folder,seed,upstream,tag=task
    base=work/str(seed)/"det"
    with np.load(base/"scores_PRIVATE.npz",allow_pickle=False) as model:
        det={k:model[k] for k in ("orig","maskap","rich","clsAP")}
    source,source_sha=read(work/str(seed)/"dev"/"last"/STOCK)
    pred,ref=read(upstream/OUTPUT)
    receipt=json.loads((upstream/"receipt.json").read_bytes())
    require(receipt["sorted_sha256"]==ref and receipt["alpha"]==.50,"Unexpected upstream")
    info={}
    for mode,alpha in [("rich",.25),("maskap",.25),("clsAP",.25),("both",.25),("both",.50)]:
        ident=mode+str(int(100*alpha))
        out=folder/tag/ident
        out.mkdir(parents=True)
        u=0
        with (out/OUTPUT).open("xb") as stream:
            for orig,row in zip(source,pred):
                iid=row["image_id"]
                rr=orig["native_ranks"]
                n=min(32,len(rr))
                require(iid==orig["image_id"] and sorted(row["native_ranks"])==rr,"IDs")
                raw=[d["score"] for d in orig["coco"]]
                require(np.allclose(raw[:n],det["orig"][u:u+n],atol=1e-6),"Fitted view mismatch")
                new=[]
                for j,rank in enumerate(row["native_ranks"]):
                    k=rr.index(rank)
                    score=row["coco"][j]["score"]
                    if k<n and raw[k]>=.03:
                        q=(.5*float(det["rich"][u+k])+.5*float(det["maskap"][u+k])) if mode=="both" else float(det[mode][u+k])
                        score=(1-alpha)*score+alpha*q
                    new.append(score)
                order=sorted(range(len(rr)),key=lambda i:-new[i])
                output=dict(image_id=iid,coco=[dict(row["coco"][j],score=new[j]) for j in order])
                for key in ["native_ids","native_ranks","boxes_cxcywh"]:
                    output[key]=[row[key][j] for j in order]
                stream.write((saved.encode(output)+"\n").encode("utf-8"))
                u+=n
        require(u==len(det["orig"]),"Extra detector scores")
        data,digest=read(out/OUTPUT)
        require(len(data)==705 and len(pred)==len(source)==705,"Images")
        def fixed(b):
            return sorted((r,q,box,c["segmentation"]["counts"]) for r,q,box,c in zip(
                b["native_ranks"],b["native_ids"],b["boxes_cxcywh"],b["coco"]))
        require(all(x["image_id"]==y["image_id"] and fixed(x)==fixed(y) for x,y in zip(pred,data)),"Mutation")
        score=saved.independent_score(root/saved.GT,data)
        print(tag,ident,round(score["AP"],5),round(score["AP75"],5),flush=True)
        info[ident]=dict(coco=score,sha256=digest)
    return tag,dict(seed=seed,upstream_sha256=ref,stock_sha256=source_sha,arms=info)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","work","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    jobs=[]
    for arg in a.runs:
        tag,up=arg.split("=",1)
        jobs.append((a.root,a.work,a.out,int(tag[:4]),Path(up),tag))
    a.out.mkdir(parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        results=dict(pool.map(run,jobs))
    (a.out/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
