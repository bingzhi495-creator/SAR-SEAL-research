"""Frozen head transfer only, on the historical author-train 74-chip reserve."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rfdetr_geofield_20261221/real"))
import metrics as m
import argparse
import json
from concurrent.futures import ProcessPoolExecutor


def evaluate(task):
    key,folder,expected=task
    rows,h=m.predictions(folder,images)
    if expected:
        assert h==expected
    assert len(rows)=={"5202":7346,"5203":7128}[key[:4]]
    assert all(r["score"]==scores[key[:4]][j] for j,r in rows.items())
    return key,m.coco_score(gt,rows)[0]


def init(a):
    global gt,images,scores
    gt,groups=m.ground_truth(a.root,"rsdd")
    images={i["id"]:[512,512] for i in gt["images"]}
    assert len(set(groups.values()))==13 and len(images)==74 and len(gt["annotations"])==81
    scores={}
    for seed in ["5202","5203"]:
        rows,_=m.predictions(a.old/seed/"rsdd/base",images)
        scores[seed]={k:r["score"] for k,r in rows.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["work","old","root","out"]:
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    tasks=[]
    for s in ["5202","5203"]:
        for k in ["base","last"]:
            tasks.append((s+"_prior_"+k,a.old/s/"rsdd"/k,None))
        for group in ["heads","ops"]:
            folder=a.work/s/group/"rsdd"
            rec=json.loads((folder/"export.json").read_bytes())
            assert rec["images"]==74 and str(rec["seed"])==s
            for k,h in rec["predictions"].items():
                tasks.append((s+"_"+group+"_"+k,folder/k,h))
    with ProcessPoolExecutor(4,initializer=init,initargs=(a,)) as pool:
        results=dict(pool.map(evaluate,tasks))
    report=dict(split="Instance-RSDD author train, historical reserve",images=74,groups=13,
                annotations=81,official_test=False,scores=results)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(len(results),{k:round(s["AP"],5) for k,s in results.items()
                        if k.endswith(("_base","_last","_native","op-oaem_roi"))})
