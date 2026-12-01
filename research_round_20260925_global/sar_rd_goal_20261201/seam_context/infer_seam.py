"""Run the same frozen VH Faster R-CNN on admitted 512 x 512 seam views."""
import argparse
import sys
from types import SimpleNamespace
import torch

from pairs import DAYS, HERE, ROOT, paths, read, save
sys.path.insert(0,str(ROOT/"third_development_signal"))
from infer import build_model, load_chart


def run(day):
    if day=="20200719" and not (HERE/"july06_thresholds.json").is_file():
        raise ValueError("Missing July 6 lock")
    _,_,out=paths(day)
    pairs=read(out/"pairs.json")
    torch.set_num_threads(2)
    model,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    model.load_state_dict(torch.load(ROOT/"rolling_origin/private/last.pt",map_location="cpu",weights_only=True))
    model.eval().cuda()
    boxes={}
    with torch.inference_mode():
        for i in range(0,len(pairs),4):
            batch=pairs[i:i+4]
            preds=model([load_chart(out/"views"/(p["id"]+".npy")) for p in batch])
            for pair,pred in zip(batch,preds):
                boxes[pair["id"]]={s:pred[s].cpu().tolist() for s in ("boxes","scores")}
    save(out/"seam_predictions.json",boxes)
    print(day,len(pairs),sum(len(v["scores"]) for v in boxes.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",choices=DAYS)
    run(p.parse_args().day)
