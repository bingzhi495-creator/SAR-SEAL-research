"""Blind full-roster scanning with saved center heatmaps; no per-object label input."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from train import DOMAINS, Heatmap, LOCAL, OUT, ROOT, normalize, read, save

DAYS = ("20200706","20200719","20200724","20200824","20200910")


def paths(day):
    if day not in DAYS:
        raise ValueError("Unregistered acquisition")
    if day in DAYS[:2]:
        footprint = ROOT/"third_development_footprint/additional"/day/"private"
        signal = ROOT/"third_development_signal/additional"/day/"private"
        focused = ROOT/"focused_ceiling/private"/day/"slc"
    else:
        footprint = signal = ROOT/"later_acquisitions"/day/"private"
        focused = ROOT/"later_paired_focus/private"/day
    return footprint,signal,dict(focused=focused,rd=signal/"images")


def centers(scores):
    if np.ptp(scores)==0:
        return dict(boxes=[],scores=[])
    mask = scores==ndimage.maximum_filter(scores,size=7,mode="nearest")
    labels,n = ndimage.label(mask,structure=np.ones((3,3),dtype=np.int8))
    ys,xs = np.nonzero(mask)
    _, first = np.unique(labels[ys,xs],return_index=True)
    # Collapse plateau ties deterministically to the first row-major local maximum.
    ys,xs = ys[first],xs[first]
    rank = np.argsort(-scores[ys,xs],kind="stable")[:100]
    vals = scores[ys[rank],xs[rank]]
    x,y = 2*xs[rank]+.5,2*ys[rank]+.5
    # The shared scorer takes box midpoints. A zero-area carrier encodes only the measured center.
    return dict(boxes=np.stack([x,y,x,y],axis=1).tolist(),scores=vals.tolist())


@torch.inference_mode()
def run(days):
    torch.set_num_threads(2)
    models = {}
    for source in DOMAINS:
        model = Heatmap().eval()
        model.load_state_dict(torch.load(LOCAL/(source+".pt"),map_location="cpu",weights_only=True))
        models[source] = model.cuda()
    for day in days:
        footprint,_,dirs = paths(day)
        keys = sorted(read(footprint/"selection.json")["chart_ids"],key=int)
        folder = LOCAL/day
        folder.mkdir(exist_ok=True)
        summary = {}
        for domain in DOMAINS:
            all_preds = {source:{} for source in DOMAINS}
            for start in range(0,len(keys),6):
                batch = keys[start:start+6]
                a = np.stack([normalize(dirs[domain]/(k+".npy")) for k in batch])
                a = torch.from_numpy(a[:,None]).cuda()
                for source,model in models.items():
                    p = model(a).sigmoid()
                    scores = (p[:,0]*(1-p[:,1])).cpu().numpy()
                    for k,field in zip(batch,scores):
                        all_preds[source][k] = centers(field)
            for source,preds in all_preds.items():
                name = source+"_to_"+domain
                (folder/(name+".json")).write_text(json.dumps(preds,separators=(",",":"),allow_nan=False),encoding="utf8")
                summary[name] = dict(charts=len(preds),total_candidates=sum(len(r["scores"]) for r in preds.values()),
                                     max_per_chart=max(len(r["scores"]) for r in preds.values()))
        save(OUT/("scan_"+day+".json"),summary)
        print(day, len(keys), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("days",nargs="+",choices=DAYS)
    run(p.parse_args().days)
