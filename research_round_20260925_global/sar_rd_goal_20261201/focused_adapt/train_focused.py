"""Fixed-budget box detector adaptation using only published focused training charts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
import tarfile
from types import MethodType, SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import torch
from torchvision.ops import box_iou

STUDY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY))
sys.path.insert(0,str(STUDY.parent/"sar_rd_cv_training_20261201"))
from train_cv import build_model


def read_training(args):
    events=json.loads(args.events.read_text())["events_by_product"]
    records={}
    with tarfile.open(args.training_xml,mode="r") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".xml"):
                patch=ET.fromstring(archive.extractfile(member).read())
                idx=patch.findtext("Scene_Info/Scene_ID").split("_")[-1]
                records[idx]=(patch.findtext("SARData/SARProduct"),patch)
    pos,neg,counts=[],[],Counter()
    image_ids=[]
    seen_products=set()
    for file in sorted(args.training_images.glob("*_SLC_VH.tiff")):
        idx=re.fullmatch(r"DB_OPENSAR_VD_(\d+)_SLC_VH",file.stem)[1]
        product,patch=records[idx]
        seen_products.add(product)
        image_ids.append(int(idx))
        true,ignored=[],[]
        nonship=0
        for obj in patch.findall(".//List_of_ships/Ship"):
            c=obj.find("Centroid_Position")
            ll=f"{float(c.findtext('Latitude')):.7f},{float(c.findtext('Longitude')):.7f}"
            source=events[product][ll]
            confident=source["confidence"] in ("HIGH","MEDIUM")
            if confident and source["is_vessel"] is False:
                nonship+=1
                continue
            b=obj.find("BoundingBox")
            try:
                coords=[float(b.findtext(f)) for f in ("Left","Top","Right","Bottom")]
                coords=np.clip(np.asarray(coords)-[1,1,0,0],0,512).tolist()
                valid=np.isfinite(coords).all() and coords[2]>coords[0] and coords[3]>coords[1]
            except (AttributeError,TypeError,ValueError):
                valid=False
            if confident and source["is_vessel"] is True and valid:
                true.append(coords)
                continue
            if not valid:
                x=float(c.findtext("Scene_Sample"))-1
                y=float(c.findtext("Scene_Line"))-1
                if not np.isfinite([x,y]).all():
                    raise ValueError("Unlocated uncertain object")
                coords=np.clip([x-8,y-8,x+9,y+9],0,512).tolist()
                counts["ignore_center_fallbacks"]+=1
            if coords[2]>coords[0] and coords[3]>coords[1]:
                ignored.append(coords)
        target=(file,true,ignored)
        counts["explicit_nonship_rows"]+=nonship
        counts["known_true_boxes"]+=len(true)
        counts["ignored_objects"]+=len(ignored)
        if true:
            pos.append(target)
        elif nonship:
            neg.append(target)
        else:
            counts["outside_two_pools"]+=1
    if len(image_ids)!=647 or len(seen_products)!=10 or not pos or not neg:
        raise ValueError("Unexpected development training cohort")
    return pos,neg,{"charts":len(image_ids),"training_products":sorted(seen_products),
                    "included_train_patch_ids":sorted(image_ids),"positive_pool":len(pos),
                    "explicit_negative_pool":len(neg),**counts}


def set_ignore_labels(candidates,unknown,labels):
    if not len(unknown):
        return
    centers=(candidates[:,:2]+candidates[:,2:])/2
    contains=((centers[:,None,:]>=unknown[None,:,:2]) & (centers[:,None,:]<=unknown[None,:,2:])).all(dim=2).any(dim=1)
    overlap=box_iou(candidates,unknown).amax(dim=1)>=.25
    labels[(labels==0)&(contains|overlap)]=-1


def mask_uncertain(model):
    original_rpn=model.rpn.assign_targets_to_anchors
    original_roi=model.roi_heads.assign_targets_to_proposals
    def assign_rpn(self,anchors,targets):
        positive=[{"boxes":t["boxes"][t["labels"]==1]} for t in targets]
        labels,boxes=original_rpn(anchors,positive)
        for a,t,l in zip(anchors,targets,labels):
            set_ignore_labels(a,t["boxes"][t["labels"]<0],l)
        return labels,boxes
    def assign_roi(self,proposals,boxes,labels):
        positive=[b[l==1] for b,l in zip(boxes,labels)]
        matches,out_labels=original_roi(proposals,positive,[l[l==1] for l in labels])
        for p,b,l,out in zip(proposals,boxes,labels,out_labels):
            set_ignore_labels(p,b[l<0],out)
        return matches,out_labels
    model.rpn.assign_targets_to_anchors=MethodType(assign_rpn,model.rpn)
    model.roi_heads.assign_targets_to_proposals=MethodType(assign_roi,model.roi_heads)


def load_chart(sample,rng):
    file,truth,ignored=sample
    a=np.abs(tifffile.imread(file)).astype("float32")
    if a.shape!=(512,512) or not np.isfinite(a).all():
        raise ValueError("Invalid training chart")
    image=torch.from_numpy(np.clip(a/max(float(np.percentile(a,99.8)),1e-6),0,1))
    boxes=torch.as_tensor(truth+ignored,dtype=torch.float32).reshape(-1,4)
    labels=torch.tensor([1]*len(truth)+[-1]*len(ignored),dtype=torch.long)
    if rng.random()<.5:
        image=image.flip(-1)
        boxes[:,[0,2]]=512-boxes[:,[2,0]]
    return image[None].repeat(3,1,1).cuda(),{"boxes":boxes.cuda(),"labels":labels.cuda()}


def shuffled(pool,rng):
    indices=list(range(len(pool)))
    while True:
        rng.shuffle(indices)
        for i in indices:
            yield pool[i]


def run(a, training=None):
    rng=random.Random(43)
    np.random.seed(43)
    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.37)
    pos,neg,summary=read_training(a) if training is None else training
    pools=[shuffled(pos,rng),shuffled(neg,rng)]
    model,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    model.load_state_dict(torch.load(a.teacher,map_location="cpu",weights_only=True))
    for n,p in model.named_parameters():
        p.requires_grad_(not n.startswith("backbone.body."))
    mask_uncertain(model)
    model.train().cuda()
    model.backbone.body.eval()
    opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.001,momentum=.9,weight_decay=.0001)
    used=set()
    loss_history=[]
    for k in range(384):
        batch=[next(pool) for pool in pools]
        used.update(s[0].name for s in batch)
        images,targets=zip(*(load_chart(c,rng) for c in batch))
        for group in opt.param_groups:
            group["lr"]=(.001 if k<288 else .00025)*min(1.,(k+1)/24)
        opt.zero_grad(set_to_none=True)
        losses=model(list(images),list(targets))
        total=sum(losses.values())
        if not torch.isfinite(total):
            raise ValueError("Nonfinite loss")
        total.backward()
        opt.step()
        loss_history.append(float(total.detach()))
        if (k+1)%64==0:
            print("steps",k+1,"mean_loss",float(np.mean(loss_history[-64:])),flush=True)
    a.weights.parent.mkdir(parents=True,exist_ok=True)
    temp=a.weights.with_suffix(".tmp")
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},temp)
    temp.replace(a.weights)
    summary.update(steps=384,seed=43,batch=2,selected_unique_training_charts=len(used),
                   per_64_step_mean_losses=[float(np.mean(loss_history[k:k+64])) for k in range(0,384,64)],
                   peak_cuda_allocated_gb=torch.cuda.max_memory_allocated()/1.e9,torch_version=str(torch.__version__),
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    a.summary.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("training-images","training-xml","events","teacher","weights","summary"):
        cli.add_argument("--"+k,type=Path,required=True)
    run(cli.parse_args())
