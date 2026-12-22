"""Export the selected DEV705 masks as plain COCO detections, then reload and score."""
from pathlib import Path
import argparse
import json
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rfdetr_geofield_20261221/real"))
from metrics import ground_truth,predictions,coco_score,STOCK


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ["root","extra","out"]:
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    src=a.extra/"union/share"
    prior=json.loads((src/"summary.json").read_bytes())
    assert prior["winner"]=="agree75"
    ref=prior["results"]["agree75"]["coco"]
    gt,_=ground_truth(a.root,"dev")
    rows,h=predictions(src/"agree75"/STOCK,{r["id"]:[800,800] for r in gt["images"]})
    assert h==prior["winner_sha256"] and len(rows)==70500
    dest=a.out/"DEV705_best_PRIVATE.coco.json"
    with dest.open("x",encoding="utf-8") as f:
        json.dump(list(rows.values()),f,separators=(",",":"),allow_nan=False)
    raw=dest.read_bytes()
    decoded=json.loads(raw)
    assert decoded==list(rows.values())
    score,_=coco_score(gt,dict(zip(rows,decoded)))
    delta=max(abs(ref[k]-v) for k,v in score.items())
    assert delta<1.e-9
    summary=dict(split="DEV705",images=705,detections=len(rows),choice="share/agree75",
                 source_sha256=h,coco_sha256=sha256(raw).hexdigest(),metrics=score,
                 max_abs_difference=delta,selected_on_dev=True)
    with (a.out/"best.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(summary)
