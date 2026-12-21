"""Recompute all DEV705 COCO scores independently with the detector's pycocotools."""
import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def check(task):
    name, path, expected, truth = task
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected["predictions_sha256"]
    detections = [d for line in raw.splitlines() for d in json.loads(line)["coco"]]
    assert len(detections) == expected["candidates"]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(truth))
        assert len(gt.imgs) == 705 and len(gt.anns) == 1782
        test = COCOeval(gt,gt.loadRes(detections),"segm")
        test.evaluate()
        test.accumulate()
        test.summarize()
    scores = dict(zip(["AP","AP50","AP75","APs","APm","APl"],100*test.stats[:6]))
    scores["AR100"] = 100*test.stats[8]
    prec = test.eval["precision"][8,:,0,0,-1]
    assert abs(test.params.iouThrs[8]-.9) < 1e-12
    scores["AP90"] = 100*float(np.mean(prec[prec>=0]))
    error = max(abs(x-expected["coco"][k]) for k,x in scores.items())
    if error > 1e-9:
        raise ValueError(f"COCO mismatch in {name}: {error}")
    return name, error


def main():
    p = argparse.ArgumentParser()
    for key in ("work","root","out"):
        p.add_argument("--"+key,required=True,type=Path)
    a = p.parse_args()
    gt = a.root/"HRSID_OFFICIAL_PNG_DEV705_AUDIT_ACTUAL_PRIVATE_20261109_01/DEV_ORIGINAL_GT_PRIVATE.json"
    assert hashlib.sha256(gt.read_bytes()).hexdigest()=="393b3da233991dc5fafc98b4ddeaa341b042d9571434ef8ce53c3f2fdada5628"
    table = json.loads(Path(__file__).with_name("results.json").read_bytes())
    tasks=[]
    for seed,kind,r in [("5202","dev",table["5202"]["dev"]["measurement"]),
                        ("5203","dev",table["5203"]["dev"]["measurement"]),
                        ("5202","nora",table["NORA"]["scoring"])]:
        assert r["pycocotools"]=="2.0.7"
        for name,v in r["arms"].items():
            if kind=="nora" and name in ("local","base"):
                assert v["predictions_sha256"]==table["5202"]["dev"]["measurement"]["arms"][name]["predictions_sha256"]
                continue
            tasks.append((seed+"_"+name,a.work/seed/kind/name/"STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl",v,gt))
    assert len(tasks)==21 and version("pycocotools")=="2.0.11"
    with ProcessPoolExecutor(max_workers=5) as pool:
        errors=dict(pool.map(check,tasks))
    report=dict(images=705,annotations=1782,streams=len(tasks),versions=["2.0.7","2.0.11"],
                metrics=["AP","AP50","AP75","APs","APm","APl","AR100","AP90"],max_abs_error=errors)
    print(report)
    a.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
