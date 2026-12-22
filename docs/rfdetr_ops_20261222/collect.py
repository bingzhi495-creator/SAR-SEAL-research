"""Verify closed experiment receipts and publish aggregate tables only."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from collections import Counter

STOCK="STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
SORTED="RERANKED_PREDICTIONS_PRIVATE.jsonl"
COLS=["AP","AP50","AP75","AP90","APs","APm","APl","AR100"]


def load(p):
    return json.loads(p.read_bytes())


def check(p,h):
    assert sha256(p.read_bytes()).hexdigest()==h,p


def write(p,rows):
    with p.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(a):
    z,x,old,out=a.work,a.extra,a.old,a.out
    rank=z/"rank"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    training=[]
    audit={"HRSID_DEV705":{"images":705,"annotations":1782,"formal_test":False},
           "candidate_counts":{"5202":67386,"5203":64859},"training":{},"independent_readbacks":{},
           "repeat_checks":{}}
    def add(family,seed,arm,scoring,m):
        assert all(math.isfinite(m[k]) for k in (COLS[:4] if family=="joint" else COLS))
        rows.append(dict(family=family,seed=seed,arm=arm,scoring=scoring,
                         **{k:round(m[k],8) if k in m else "" for k in COLS}))
    def fields(family,tag,data):
        s,arm=tag.split("_",1)
        for name,m in data["coco"].items():
            add(family,s,arm,name,m)
    for group in ["primary","controls","nora_last","views","more"]:
        report=load(rank/(group+".json"))
        for tag,item in report["results"].items():
            fields(group,tag,item)
            if group=="more":
                s,k=tag.split("_")
                check(x/"anchor"/s/k/STOCK,item["predictions_sha256"])
    for seed,res in load(rank/"query.json")["results"].items():
        for arm,data in res["arms"].items():
            fields("query",seed+"_"+arm,data)
    for seed in ["5202","5203"]:
        n=audit["candidate_counts"][seed]
        s=z/seed
        for group in ["heads","ops","std","det","follow","anchor","mirror","scale"]:
            if group=="anchor":
                p=z/"anchor"/seed
                ref=load(p/"anchor.json")
                digest={k:u["stock_sha256"] for k,u in ref["counts"].items()}
            elif group=="mirror":
                p=x/"mirror"/seed
                ref=load(p/"export.json")
                digest=ref["predictions"]
            elif group=="scale":
                p=s/group
                ref=load(p/"export.json")
                digest={k:u["sha256"] for k,u in ref["results"].items()}
                assert all(u["images"]==705 for u in ref["results"].values())
            else:
                p=s/group if group=="follow" else s/group/"dev"
                ref=load(p/"export.json")
                digest=ref["predictions"]
            assert str(ref["seed"])==seed and ref.get("images",705)==705
            if group in ("heads","ops","std"):
                train=load(p.parent/"train.json")
                assert train["order"]==load(z/"5202"/group/"train.json")["order"]
                assert (train["steps"],train["images"],train["matched"])==(
                        (300,1200,3575) if group=="ops" else (735,2937,9256))
                assert train["arms"].keys()==digest.keys()
                audit["training"][seed+"_"+group]={k:train[k] for k in ("steps","images","matched","lr","order")}
                for k,u in train["arms"].items():
                    check(p.parent/(k+".pt"),u["sha256"])
                    training.append(dict(seed=seed,group=group,arm=k,
                        **{name:u[name] for name in ("trainable","initial_max_mask_diff","grad_norm_1",
                                                     "grad_norm_3","loss_mean")}))
            if group=="det":
                assert ref["fit_images"]==2937
                audit["training"][seed+"_det"]=dict(images=ref["fit_images"],queries=ref["fit_queries"])
                for k,m in ref["runs"].items():
                    check(p.parent/(k+".pt"),m["digest"])
            metrics=load(rank/(group+seed[-1]+".json"))["results"]
            assert len(metrics)==len(digest)
            for k,h in digest.items():
                check(p/k/STOCK,h)
                tag=seed+"_"+k
                data=metrics[tag]
                assert h==data["predictions_sha256"]
                if group!="scale":
                    assert data["candidates"]==n
                fields(group,tag,data)
        # Count even pixel-level differences in the training replay.
        for tag,left,right in [("last",old/seed/"dev/last",s/"heads/dev/last_std"),
                               ("native",s/"heads/dev/last_native",s/"std/dev/last_native")]:
            diff=0
            with (left/STOCK).open("rb") as f,(right/STOCK).open("rb") as g:
                for i,(a0,b0) in enumerate(zip(f,g,strict=True),1):
                    u,v=json.loads(a0),json.loads(b0)
                    assert u["image_id"]==v["image_id"] and u["native_ranks"]==v["native_ranks"]
                    for det,rep in zip(u["coco"],v["coco"],strict=True):
                        assert det["score"]==rep["score"]
                        diff+=int(det["segmentation"]!=rep["segmentation"])
            assert i==705
            audit["repeat_checks"][seed+"_"+tag]=dict(changed_masks=diff,count=n)
        tag="main" if seed=="5202" else "repeat"
        data=load(rank/(tag+".json"))["results"]
        folder=z/"vote"/tag
        ref=load(folder/"vote.json")
        for k,d in data.items():
            assert d["predictions_sha256"]==ref["digests"][k] and d["candidates"]==ref["counts"][k]
            check(folder/k/STOCK,d["predictions_sha256"])
            fields("fusion",seed+"_"+k,d)
    for directory in (z/"nora",x/"nora"):
        for p in sorted(directory.glob("*/score.json")):
            data=load(p)
            assert data["annotations"]==1782 and data["counts"]["images"]==705
            s,arm=p.parent.name.split("_",1)
            s={"main":"5202","repeat":"5203"}.get(s,s)
            for k,v in data["coco"].items():
                check(p.parent/k/STOCK,data["predictions"][k])
                add("nora",s,arm,k,v)
    for s,u in load(rank/"joint/sweep.json")["scores"].items():
        for k,m in u["sweep"].items():
            add("joint",s,"last_mean8",k,m)
    for folder in [rank/"export_single",rank/"joint/fit_selected",rank/"joint/dev_selected"]+sorted(
            p.parent for p in (x/"rank").glob("*/verification.json")):
        verified=load(folder/"verification.json")["results"]
        name=folder.name
        audit["independent_readbacks"][name]=len(verified)
        for k,record in verified.items():
            check(folder/k/SORTED,record["sorted_sha256"])
            assert all(v["max_abs_difference"]<=1e-9 for v in record["coco"].values())
            if folder.parent==x/"rank":
                full=load(folder/"reference.json")["results"][k]
                assert full["predictions_sha256"]==record["stock_sha256"]
                fields("transfer",name+"_"+k,full)
    for path in sorted((x/"stack").glob("*/report.json")):
        for tag,data in load(path).items():
            seed,arm=tag.split("_",1)
            for k,entry in data["arms"].items():
                check(path.parent/tag/k/SORTED,entry["sha256"])
                add("stack",seed,arm,k,entry["coco"])
    for path in sorted((x/"union").glob("*/summary.json")):
        info=load(path)
        assert (info["images"],info["annotations"])==(705,1782)
        check(path.parent/info["winner"]/STOCK,info["winner_sha256"])
        for k,item in info["results"].items():
            add("union",k if k in ("5202","5203") else "5202+5203",path.parent.name,k,item["coco"])
    bootstrap={p.stem:load(p) for p in sorted(rank.glob("paired_*.json"))}
    with (out/"paired.json").open("x",encoding="utf-8") as f:
        json.dump(bootstrap,f,indent=2,allow_nan=False)
        f.write("\n")
    key=lambda u:tuple(u[k] for k in ("family","seed","arm","scoring"))
    assert len({key(u) for u in rows})==len(rows)
    audit["rows_by_family"]=dict(Counter(r["family"] for r in rows))
    write(out/"scores.csv",sorted(rows,key=key))
    write(out/"training.csv",training)
    reserve=load(rank/"reserve.json")
    assert len(reserve["scores"])==60 and reserve["images"]==74 and reserve["annotations"]==81
    with (out/"reserve.json").open("x",encoding="utf-8") as f:
        json.dump(reserve,f,indent=2,allow_nan=False)
        f.write("\n")
    with (out/"checks.json").open("x",encoding="utf-8") as f:
        json.dump(audit,f,indent=2,allow_nan=False)
        f.write("\n")
    print(len(rows),audit["rows_by_family"],audit["repeat_checks"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("work","extra","old","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
