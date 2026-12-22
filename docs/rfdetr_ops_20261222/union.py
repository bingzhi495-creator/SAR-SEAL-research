"""Merge two verified RF-DETR score streams at fixed COCO maxDets=100.

Both the upstream four-regressor blend and this exploratory comparison use
DEV705 for selection. The best row measures development-set performance.
No logit averaging, box changes, new training or labels in matching.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT = "HRSID_OFFICIAL_PNG_DEV705_AUDIT_ACTUAL_PRIVATE_20261109_01/DEV_ORIGINAL_GT_PRIVATE.json"
GT_SHA = "393b3da233991dc5fafc98b4ddeaa341b042d9571434ef8ce53c3f2fdada5628"
SOURCE = "RERANKED_PREDICTIONS_PRIVATE.jsonl"
STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
SEEDS = (5202, 5203)
# Cross-model mask IoU threshold, paired score, single score factor, final NMS.
ARMS = {
    "top100": (None, "max", 1., None),
    "nms50": (None, "max", 1., .50),
    "nms65": (None, "max", 1., .65),
    "pair50": (.50, "max", 1., None),
    "max80": (.50, "max", .80, None),
    "avg80": (.50, "avg", .80, None),
    "blend80": (.50, "blend", .80, None),
    "blend80_nms": (.50, "blend", .80, .65),
    "agree75": (.50, "agree", .75, None),
    "agree75_nms": (.50, "agree", .75, .65),
    "agree75_strict": (.65, "agree", .75, .65),
    "agree75_loose": (.35, "agree", .75, .65),
}


def read_source(work, extra, mode, seed):
    views = {"two": 2, "eight": 8}
    parent = (work/"rank/joint/dev_selected" if mode == "single"
              else extra/"rank"/f"{seed}_a{views[mode]}tight")
    name = str(seed) if mode == "single" else "meanF"
    verification = json.loads((parent/"verification.json").read_bytes())
    assert verification["gt_sha256"] == GT_SHA and verification["images"] == 705
    ref = verification["results"][name]
    assert ref["stable_order"] and ref["exact_mask_and_box_identity"]
    assert ref["branch"] == "ensemble_0.50" and ref["alpha"] == .50
    stream = (parent/name/SOURCE).read_bytes()
    assert sha256(stream).hexdigest() == ref["sorted_sha256"]
    data = {}
    for line in stream.splitlines():
        row = json.loads(line)
        iid = row["image_id"]
        assert iid not in data
        data[iid] = row
        scores = [r["score"] for r in row["coco"]]
        assert scores == sorted(scores, reverse=True) and 0 <= min(scores) <= max(scores) <= 1
        assert all(r["category_id"] == 1 and r["image_id"] == iid and
                   r["segmentation"]["size"] == [800,800] for r in row["coco"])
    assert len(data) == 705 and sum(len(v["coco"]) for v in data.values()) == ref["candidates"]
    return data, ref


def pairs(overlap, scores, split, threshold):
    """Process highest score first, prefer a high-score overlapping partner.

    Ties preserve the input order (5202 before 5203). Each selected mask
    appears once. Suppressed partners never become separate proposals.
    """
    order = np.argsort(-scores, kind="stable")
    if threshold is None:
        return [(i,-1) for i in order]
    taken = np.zeros(len(order), bool)
    used = []
    for i in order:
        if taken[i]:
            continue
        taken[i] = True
        sl = slice(split,None) if i < split else slice(0,split)
        eligible = (overlap[i,sl] >= threshold) & ~taken[sl]
        j = -1
        if eligible.any():
            merit = overlap[i,sl]*scores[sl]
            j = int(np.argmax(np.where(eligible,merit,-1.))) + (sl.start or 0)
            assert scores[i] >= scores[j] and (i < split) != (j < split)
            taken[j] = True
        used.append((i,j))
    return used


def merge(matches, scores, overlap, recipe):
    _, mode, single_factor, nms = recipe
    rows = []
    for i,j in matches:
        hi = scores[i]
        if j < 0:
            score = single_factor*hi
        elif mode == "max":
            score = hi
        elif mode == "avg":
            score = .5*(hi+scores[j])
        else:
            score = .75*hi+.25*scores[j]
            if mode == "agree":
                score *= .65+.35*overlap[i,j]
        rows.append((int(i),int(j),float(score)))
    rows.sort(key=lambda r:-r[2])
    if nms is None:
        return rows[:100]
    out = []
    blocked = np.zeros(len(scores),bool)
    for row in rows:
        i = row[0]
        if blocked[i]:
            continue
        out.append(row)
        if len(out) == 100:
            break
        blocked |= overlap[i] >= nms
    return out


def evaluate(coco, data, selections):
    predictions = []
    counts = Counter()
    for iid, rows in selections.items():
        left, right = data[iid]
        assert 0 < len(rows) <= 100
        for i,j,s in rows:
            seed = int(i >= len(left["coco"]))
            source = (left,right)[seed]
            slot = i - seed*len(left["coco"])
            predictions.append(dict(source["coco"][slot], score=s))
            counts["paired" if j >= 0 else "unpaired"] += 1
            counts[f"mask_{SEEDS[seed]}"] += 1
    with redirect_stdout(StringIO()):
        dt = coco.loadRes(predictions)
        ev = COCOeval(coco, dt, "segm")
        ev.params.catIds = [1]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    assert ev.params.maxDets == [1,10,100]
    names = "AP AP50 AP75 APs APm APl AR1 AR10 AR100 ARs ARm ARl".split()
    metrics = {k:100*float(v) for k,v in zip(names,ev.stats,strict=True)}
    p = ev.eval["precision"][np.isclose(ev.params.iouThrs,.90),:,0,0,-1]
    metrics["AP90"] = 100*float(p[p>=0].mean())
    return dict(coco=metrics,candidates=len(predictions),counts=counts)


def save(path, data, selections):
    path.parent.mkdir()
    with path.open("xb") as f:
        for iid, rows in selections.items():
            def origin(i):
                k = int(i >= len(data[iid][0]["coco"]))
                row = data[iid][k]
                slot = i - k*len(data[iid][0]["coco"])
                return [SEEDS[k], row["native_ranks"][slot], row["native_ids"][slot]]
            preds = data[iid][0]["coco"] + data[iid][1]["coco"]
            item = dict(image_id=iid,native_ranks=list(range(1,len(rows)+1)),
                        coco=[dict(preds[i],score=s) for i,_,s in rows],
                        origin_seed_rank_query=[origin(i) for i,_,_ in rows],
                        paired_seed_rank_query=[origin(j) if j>=0 else None for _,j,_ in rows])
            f.write((json.dumps(item,separators=(",",":"),allow_nan=False)+"\n").encode())
    return sha256(path.read_bytes()).hexdigest()


def run(root,work,extra,mode):
    t = perf_counter()
    left,a = read_source(work,extra,mode,5202)
    right,b = read_source(work,extra,mode,5203)
    assert left.keys() == right.keys() and a["selection_sha256"] == b["selection_sha256"]
    out = extra/"union"/mode
    out.mkdir(parents=True,exist_ok=False)
    data = {iid:(left[iid],right[iid]) for iid in left}
    selections = {k:{} for k in ("5202","5203",*ARMS)}
    for n,(iid,(x,y)) in enumerate(data.items(),1):
        dets = x["coco"] + y["coco"]
        scores = np.asarray([r["score"] for r in dets])
        rles = [r["segmentation"] for r in dets]
        split = len(x["coco"])
        iou = np.nan_to_num(mask.iou(rles,rles,[0]*len(rles)), nan=0.)
        selections["5202"][iid] = [(i,-1,float(scores[i])) for i in range(split)]
        selections["5203"][iid] = [(i,-1,float(scores[i])) for i in range(split,len(dets))]
        matched = {k:pairs(iou,scores,split,k) for k in {v[0] for v in ARMS.values()}}
        for key,recipe in ARMS.items():
            selections[key][iid] = merge(matched[recipe[0]],scores,iou,recipe)
        if n%200==0:
            print(mode,n,round(perf_counter()-t,2),flush=True)
    raw = (root/GT).read_bytes()
    assert sha256(raw).hexdigest() == GT_SHA
    coco = COCO()
    coco.dataset = json.loads(raw)
    coco.createIndex()
    assert data.keys() == coco.imgs.keys() and len(coco.anns)==1782
    results = {}
    for k,rows in selections.items():
        results[k] = evaluate(coco,data,rows)
        metrics = results[k]["coco"]
        if k in ("5202","5203"):
            ref = (a if k=="5202" else b)["coco"]["ensemble_0.50"]
            assert all(abs(metrics[j]-ref[j])<1.e-9 for j in ref if j in metrics)
        print(mode,k,*[round(metrics[j],5) for j in ("AP","AP75","AR100")],flush=True)
    winner = max(ARMS,key=lambda k:results[k]["coco"]["AP"])
    digest = save(out/winner/STOCK,data,selections[winner])
    report = dict(split="DEV705", images=705, annotations=1782, gt_sha256=GT_SHA,
                  mode=mode,pycocotools=version("pycocotools"),units="percentage points",
                  selection="Exploratory DEV705 selection of both four-model blend 0.50 and union rule",
                  inputs={"5202":a["sorted_sha256"],"5203":b["sorted_sha256"]},
                  recipes=ARMS, results=results,winner=winner,winner_sha256=digest,
                  seconds=perf_counter()-t)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print(mode,"winner",winner,round(report["seconds"],2),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for name in ("root","work","extra"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=("single","two","eight"),required=True)
    args=p.parse_args()
    run(args.root,args.work,args.extra,args.mode)
