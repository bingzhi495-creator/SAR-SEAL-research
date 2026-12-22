"""Post-screen test of the unchanged union rules on d4equal meanF exports.

Each stream already incorporates the shared planes. Treat these as two
dependent score streams. Their agreement is not independent replication.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import union as u


def verified(extra):
    paths = [extra/"rank"/f"{s}_d4equal" for s in u.SEEDS]
    # Verify both receipts before opening either prediction stream.
    records = [json.loads((folder/"verification.json").read_bytes()) for folder in paths]
    assert all(r["gt_sha256"] == u.GT_SHA and r["images"] == 705 and r["annotations"] == 1782
               for r in records)
    refs = [r["results"]["meanF"] for r in records]
    assert refs[0]["selection_sha256"] == refs[1]["selection_sha256"]
    assert all(r["branch"]=="ensemble_0.50" and r["alpha"]==.5 and r["stable_order"]
               and r["exact_mask_and_box_identity"] for r in refs)
    sources = []
    for path,ref in zip(paths,refs):
        src = (path/"meanF"/u.SOURCE).read_bytes()
        assert sha256(src).hexdigest()==ref["sorted_sha256"]
        rows = {}
        for line in src.splitlines():
            row = json.loads(line)
            i = row["image_id"]
            assert i not in rows
            scores = [x["score"] for x in row["coco"]]
            assert 0<=min(scores)<=max(scores)<=1 and scores==sorted(scores,reverse=True)
            assert all(d["image_id"]==i and d["category_id"]==1 and d["segmentation"]["size"]==[800,800]
                       for d in row["coco"])
            rows[i] = row
        assert len(rows)==705 and sum(len(x["coco"]) for x in rows.values())==ref["candidates"]
        sources.append(rows)
    assert sources[0].keys()==sources[1].keys()
    return {i:(sources[0][i],sources[1][i]) for i in sources[0]}, dict(zip(map(str,u.SEEDS),refs))


def run(root,extra):
    t = perf_counter()
    data,refs = verified(extra)
    out = extra/"union/share"
    out.mkdir(exist_ok=False)
    proposals = {k:{} for k in (*refs,*u.ARMS)}
    for iid,(a,b) in data.items():
        dets = a["coco"]+b["coco"]
        s = u.np.asarray([r["score"] for r in dets])
        masks = [r["segmentation"] for r in dets]
        iou = u.np.nan_to_num(u.mask.iou(masks,masks,[0]*len(dets)),nan=0.)
        split = len(a["coco"])
        proposals["5202"][iid] = [(i,-1,float(s[i])) for i in range(split)]
        proposals["5203"][iid] = [(i,-1,float(s[i])) for i in range(split,len(dets))]
        matches = {k:u.pairs(iou,s,split,k) for k in {v[0] for v in u.ARMS.values()}}
        for k,recipe in u.ARMS.items():
            proposals[k][iid] = u.merge(matches[recipe[0]],s,iou,recipe)
    raw = (root/u.GT).read_bytes()
    assert sha256(raw).hexdigest()==u.GT_SHA
    coco = u.COCO()
    coco.dataset = json.loads(raw)
    coco.createIndex()
    assert coco.imgs.keys()==data.keys() and len(coco.anns)==1782
    results = {}
    for k,rows in proposals.items():
        results[k] = u.evaluate(coco,data,rows)
        scores = results[k]["coco"]
        if k in refs:
            expected = refs[k]["coco"]["ensemble_0.50"]
            assert all(abs(scores[m]-expected[m])<1.e-9 for m in expected if m in scores)
        print(k, scores["AP"], scores["AP75"], scores["AR100"], flush=True)
    winner = max(u.ARMS, key=lambda k:results[k]["coco"]["AP"])
    digest = u.save(out/winner/u.STOCK,data,proposals[winner])
    if winner != "agree75":
        results["agree75"]["stock_sha256"] = u.save(out/"agree75"/u.STOCK,data,proposals["agree75"])
    report = dict(mode="share",split="DEV705",images=705,annotations=1782,gt_sha256=u.GT_SHA,
                  pycocotools=u.version("pycocotools"),units="percentage points",
                  selection="DEV-selected d4equal meanF inputs and four-model blend 0.50, dependent streams",
                  inputs={k:v["sorted_sha256"] for k,v in refs.items()},recipes=u.ARMS,
                  results=results,primary="agree75",winner=winner,winner_sha256=digest,
                  seconds=perf_counter()-t)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("winner",winner,report["seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--extra",type=Path,required=True)
    args = p.parse_args()
    run(args.root,args.extra)
