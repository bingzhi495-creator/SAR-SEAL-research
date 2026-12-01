"""Instrument a fixed trained detector at RPN, ROI regression, classification, NMS and truncation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent


def save(path,value,compact=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=None if compact else 2,separators=(",",":") if compact else None)+"\n",encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def artifacts(model,date):
    signal=ROOT/"third_development_signal/additional"/date/"private"
    if model=="early":
        return ROOT/"early_disjoint/private/last.pt",signal/"early.json",signal
    split="calibration" if date=="20200706" else "target"
    return ROOT/"rolling_origin/private/last.pt",ROOT/"rolling_origin/private"/(split+"_boxes.json"),signal


def scan(family,date,selected=None):
    import torch
    from torchvision.ops import boxes as box_ops
    sys.path.insert(0,str(ROOT/"third_development_signal"))
    from infer import load_chart,build_model
    weight,baseline,signal=artifacts(family,date)
    prior=read(baseline)
    keys=sorted(prior)
    assert set(keys)==set(p.stem for p in (signal/"images").glob("*.npy"))
    torch.set_num_threads(2)
    net,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    net.eval().cuda()
    roi=net.roi_heads
    initial=roi.score_thresh,roi.detections_per_img
    assert initial==(.005,100)
    config=dict(rpn_pre_nms=net.rpn.pre_nms_top_n(),rpn_post_nms=net.rpn.post_nms_top_n(),
                rpn_nms=net.rpn.nms_thresh,roi_nms=roi.nms_thresh,roi_score=initial[0],output_cap=initial[1])
    dst=OUT/family/date
    pred=defaultdict(dict)
    torch.cuda.synchronize()
    start=perf_counter()
    with torch.inference_mode():
        for j in range(0,len(keys),4):
            group=keys[j:j+4]
            images=[load_chart(signal/"images"/(k+".npy")) for k in group]
            transformed,_=net.transform(images,None)
            features=net.backbone(transformed.tensors)
            proposals,_=net.rpn(transformed,features,None)
            pooled=roi.box_roi_pool(features,proposals,transformed.image_sizes)
            logits,deltas=roi.box_predictor(roi.box_head(pooled))
            raw=roi.box_coder.decode(deltas,proposals).split([len(z) for z in proposals],0)
            scores=torch.softmax(logits,-1)[:,1].split([len(z) for z in proposals],0)
            def output(tag,boxes,confidence):
                rows=[dict(boxes=b,scores=s) for b,s in zip(boxes,confidence)]
                rows=net.transform.postprocess(rows,transformed.image_sizes,[v.shape[-2:] for v in images])
                for k,row in zip(group,rows):
                    pred[tag][k]={f:row[f].cpu().tolist() for f in ("boxes","scores")}
            roi.score_thresh,roi.detections_per_img=initial
            orig_b,orig_s,_=roi.postprocess_detections(logits,deltas,proposals,transformed.image_sizes)
            output("baseline",orig_b,orig_s)
            if date=="20200706":
                output("rpn",proposals,scores)
                boxes=[box_ops.clip_boxes_to_image(b[:,1],size) for b,size in zip(raw,transformed.image_sizes)]
                output("regressed",boxes,scores)
                valid=[box_ops.remove_small_boxes(b,1e-2) for b in boxes]
                output("size_valid",[b[v] for b,v in zip(boxes,valid)],[s[v] for s,v in zip(scores,valid)])
                valid_score=[v[s[v]>initial[0]] for s,v in zip(scores,valid)]
                output("floor_valid",[b[v] for b,v in zip(boxes,valid_score)],[s[v] for s,v in zip(scores,valid_score)])
                roi.score_thresh,roi.detections_per_img=0.,config["rpn_post_nms"]
                all_b,all_s,_=roi.postprocess_detections(logits,deltas,proposals,transformed.image_sizes)
                output("nms_all",all_b,all_s)
                for limit in (100,300):
                    output("zero"+str(limit),[v[:limit] for v in all_b],[s[:limit] for s in all_s])
            elif selected!="baseline":
                cap={"zero100":100,"zero300":300}[selected]
                roi.score_thresh,roi.detections_per_img=0.,cap
                b,s,_=roi.postprocess_detections(logits,deltas,proposals,transformed.image_sizes)
                output(selected,b,s)
    torch.cuda.synchronize()
    wall=perf_counter()-start
    assert pred["baseline"]==prior,"Instrumented standard run must exactly reproduce all saved boxes and scores."
    for name,rows in pred.items():
        save(dst/"private"/(name+".json"),rows,True)
    result=dict(family=family,date=date,charts=len(keys),config=config,reference_replay_exact=True,
                candidates={k:sum(len(v["scores"]) for v in rows.values()) for k,rows in pred.items()},
                batch=4,shared_forward_elapsed_s=wall,gpu=torch.cuda.get_device_name(),
                forward_scope="all charts, shared backbone and proposal features, including host chart load and result conversion; excludes JSON write")
    save(dst/"scan.json",result)
    print(family,date,result["candidates"],wall,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("family",choices=("early","expanded"))
    p.add_argument("stage",choices=("calibrate","holdout"))
    a=p.parse_args()
    if a.stage=="calibrate":
        scan(a.family,"20200706")
    else:
        decision=read(OUT/a.family/"selection.json")
        if decision["chosen"]:
            scan(a.family,"20200719",decision["chosen"])
        else:
            print("No eligible calibration result.")
