"""Train one same-budget detector with verified non-vessels as a separate annotated foreground class."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import tarfile
from xml.etree import ElementTree as ET
import numpy as np
import torch

from model import three_class
from train_focused import read_training,load_chart,shuffled


def nonship_annotations(a,allowed):
    ev=json.loads(a.events.read_text())["events_by_product"];result={};counts=Counter()
    with tarfile.open(a.training_xml,mode="r") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith(".xml"):
                continue
            p=ET.fromstring(archive.extractfile(entry).read())
            idx=p.findtext("Scene_Info/Scene_ID").split("_")[-1]
            if idx not in allowed:
                continue
            seen,ignore=[],[]
            for s in p.findall(".//List_of_ships/Ship"):
                c=s.find("Centroid_Position")
                key=f"{float(c.findtext('Latitude')):.7f},{float(c.findtext('Longitude')):.7f}"
                role=ev[p.findtext("SARData/SARProduct")][key]
                if role["is_vessel"] is not False or role["confidence"] not in ("HIGH","MEDIUM"):
                    continue
                b=s.find("BoundingBox")
                if b is not None:
                    raw=[float(b.findtext(f)) for f in ("Left","Top","Right","Bottom")]
                    z=np.clip(np.asarray(raw)-[1,1,0,0],0,512).tolist()
                    if np.isfinite(z).all() and z[2]>z[0] and z[3]>z[1]:
                        seen.append(z)
                        continue
                x,y=[float(c.findtext("Scene_"+tag))-1 for tag in ("Sample","Line")]
                z=np.clip([x-8,y-8,x+9,y+9],0,512).tolist()
                if z[2]>z[0] and z[3]>z[1]:
                    ignore.append(z)
            counts["nonship_valid_boxes"]+=len(seen);counts["nonship_center_ignored"]+=len(ignore)
            result[idx]=(seen,ignore)
    return result,counts


def run(a):
    rng=random.Random(43);np.random.seed(43);torch.manual_seed(43);torch.cuda.manual_seed_all(43)
    torch.backends.cudnn.benchmark=False;torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.37)
    pos,neg,original=read_training(a)
    allowed={c[0].stem.split("_")[3] for c in pos+neg}
    index,counts=nonship_annotations(a,allowed)
    if len(index)!=647 or counts["nonship_valid_boxes"]+counts["nonship_center_ignored"]!=original["explicit_nonship_rows"]:
        raise ValueError("Explicit nonship accounting mismatch")
    pools=[shuffled(pos,rng),shuffled(neg,rng)]
    net,delta=three_class(a.teacher)
    for n,v in net.named_parameters():
        v.requires_grad_(not n.startswith("backbone.body."))
    net.train().cuda();net.backbone.body.eval()
    opt=torch.optim.SGD([p for p in net.parameters() if p.requires_grad],lr=.001,momentum=.9,weight_decay=.0001)
    all_loss=[];used=set()
    for k in range(384):
        batch=[next(pool) for pool in pools];images=[];targets=[]
        for path,ships,ignore in batch:
            others,extra=index[path.stem.split("_")[3]]
            imagesample,target=load_chart((path,ships+others,ignore+extra),rng)
            target["labels"][len(ships):len(ships)+len(others)]=2
            images.append(imagesample);targets.append(target);used.add(path.stem)
        for group in opt.param_groups:
            group["lr"]=(.001 if k<288 else .00025)*min(1.,(k+1)/24)
        opt.zero_grad(set_to_none=True);terms=net(images,targets);loss=sum(terms.values())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite multiclass loss")
        loss.backward();opt.step();all_loss.append(float(loss.detach()))
        if (k+1)%64==0:
            print(k+1,np.mean(all_loss[-64:]),flush=True)
    a.weights.parent.mkdir(exist_ok=True,parents=True)
    temp=a.weights.with_suffix(".tmp");torch.save({k:v.cpu() for k,v in net.state_dict().items()},temp);temp.replace(a.weights)
    output={"charts":original["charts"],"positive_pool":len(pos),"negative_pool":len(neg),
            "known_true_boxes":original["known_true_boxes"],"original_uncertain_regions":original["ignored_objects"],
            **counts,"selected_unique_training_charts":len(used),"updates":384,"batch":2,"seed":43,
            "initial_ship_probability_abs_error":delta,"trainable_parameters":sum(p.numel() for p in net.parameters() if p.requires_grad),
            "loss_per_64":[float(np.mean(all_loss[i:i+64])) for i in range(0,384,64)]}
    a.summary.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("training-images","training-xml","events","teacher","weights","summary"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
