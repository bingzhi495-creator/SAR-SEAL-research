"""Paired follow-up to union.py, applying the same rules after both25 rescoring.

The main contrast holds the merge rule agree75 fixed. Other pre-existing
variants are sensitivity checks. All choices are development-set exploration.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import union as u

RULES = {k:u.ARMS[k] for k in ("agree75", "blend80", "avg80", "max80", "agree75_nms")}


def read_heads(work,extra,mode,seed):
    if mode=="share":
        import union_share
        sources,refs=union_share.verified(extra)
        src={i:rows[u.SEEDS.index(seed)] for i,rows in sources.items()}
        ref=refs[str(seed)]
        key=f"{seed}_d4equal"
    else:
        src, ref = u.read_source(work,extra,mode,seed)
        key = f"{seed}_a{2 if mode=='two' else 8}tight"
    tag = key+"_meanF"
    dest = extra/"stack"/key
    record = json.loads((dest/"report.json").read_bytes())[tag]
    assert record["seed"] == seed and record["upstream_sha256"] == ref["sorted_sha256"]
    current = record["arms"]["both25"]
    stream = (dest/tag/"both25"/u.SOURCE).read_bytes()
    assert sha256(stream).hexdigest() == current["sha256"]
    data = {}
    def identity(row):
        return sorted((rank,q,box,d["segmentation"]) for rank,q,box,d in zip(
            row["native_ranks"],row["native_ids"],row["boxes_cxcywh"],row["coco"],strict=True))
    for line in stream.splitlines():
        row = json.loads(line)
        i = row["image_id"]
        assert i not in data and identity(row) == identity(src[i])
        assert all(d["category_id"] == 1 and d["image_id"] == i for d in row["coco"])
        scores = [d["score"] for d in row["coco"]]
        assert scores == sorted(scores,reverse=True) and 0<=min(scores)<=max(scores)<=1
        data[i] = row
    assert data.keys() == src.keys()
    return data,current


def run(root,work,extra,mode):
    t = perf_counter()
    (left,a),(right,b) = [read_heads(work,extra,mode,s) for s in u.SEEDS]
    assert left.keys()==right.keys()
    out = extra/"union"/(mode+"_heads")
    out.mkdir(exist_ok=False)
    data = {i:(left[i],right[i]) for i in left}
    selections = {k:{} for k in ("5202","5203",*RULES)}
    for iid,(x,y) in data.items():
        dets = x["coco"]+y["coco"]
        split = len(x["coco"])
        scores = u.np.asarray([d["score"] for d in dets])
        masks = [d["segmentation"] for d in dets]
        iou = u.np.nan_to_num(u.mask.iou(masks,masks,[0]*len(masks)),nan=0.)
        selections["5202"][iid] = [(i,-1,float(scores[i])) for i in range(split)]
        selections["5203"][iid] = [(i,-1,float(scores[i])) for i in range(split,len(dets))]
        matches = u.pairs(iou,scores,split,.5)
        for k,recipe in RULES.items():
            assert recipe[0]==.50
            selections[k][iid] = u.merge(matches,scores,iou,recipe)
    raw = (root/u.GT).read_bytes()
    assert sha256(raw).hexdigest()==u.GT_SHA
    coco = u.COCO()
    coco.dataset = json.loads(raw)
    coco.createIndex()
    assert data.keys()==coco.imgs.keys() and len(coco.anns)==1782
    previous = json.loads((out.parent/mode/"summary.json").read_bytes())
    assert previous["gt_sha256"]==u.GT_SHA
    results = {}
    for k,rows in selections.items():
        result = u.evaluate(coco,data,rows)
        if k in ("5202","5203"):
            ref = (a if k=="5202" else b)["coco"]
            assert all(abs(result["coco"][j]-ref[j])<1e-9 for j in ref)
        else:
            assert previous["recipes"][k] == list(RULES[k])
        result["delta_vs_same_rule"] = {j:v-previous["results"][k]["coco"][j]
                                        for j,v in result["coco"].items()}
        results[k] = result
        print(mode,k,result["coco"]["AP"],result["delta_vs_same_rule"]["AP"],flush=True)
    winner = max(RULES,key=lambda k:results[k]["coco"]["AP"])
    digest = u.save(out/winner/u.STOCK,data,selections[winner])
    if winner != "agree75":
        results["agree75"]["stock_sha256"] = u.save(out/"agree75"/u.STOCK,data,selections["agree75"])
    report = dict(mode=mode+"_heads",split="DEV705",images=705,annotations=1782,gt_sha256=u.GT_SHA,
                  pycocotools=u.version("pycocotools"),units="percentage points",
                  selection="Post-screen both25 scoring on DEV-selected four-model blend 0.50",
                  inputs={"5202":a["sha256"],"5203":b["sha256"]},recipes=RULES,
                  results=results,primary="agree75",winner=winner,winner_sha256=digest,
                  seconds=perf_counter()-t)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print(mode,"winner",winner,round(report["seconds"],2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("root","work","extra"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=("two","eight","share"),required=True)
    a=p.parse_args()
    run(a.root,a.work,a.extra,a.mode)
