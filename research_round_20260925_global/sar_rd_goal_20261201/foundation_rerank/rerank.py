"""Compare frozen two-channel SAR and random ResNet50 features on identical blind proposals."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torchvision.models import resnet50
from torchvision.ops import roi_align

from fetch_weights import SHA256


def xyz(lat,lon):
    lat,lon=np.deg2rad(lat),np.deg2rad(lon)
    return 6371008.8*np.stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)),axis=-1)


def training_targets(records,candidates):
    rows={}
    for item in records:
        key=item["id"]
        root=ET.parse(item["xml"]).getroot()
        corner=root.find("ProcessingData/Corner_Coord")
        ships=root.findall(".//List_of_ships/Ship")
        if len(ships)!=len(item["objects"]):
            raise ValueError("Training source order mismatch")
        truth=xyz([float(s.findtext("Centroid_Position/Latitude")) for s in ships],
                  [float(s.findtext("Centroid_Position/Longitude")) for s in ships])
        box=np.asarray(candidates[key]["boxes"]).reshape(-1,4)
        u=(box[:,0]+box[:,2])/1022
        v=(box[:,1]+box[:,3])/1022
        def at(field):
            a=np.fromstring(corner.findtext(field),sep=" ")
            return (1-v)*((1-u)*a[0]+u*a[1])+v*((1-u)*a[3]+u*a[2])
        points=xyz(at("Latitude"),at("Longitude"))
        ds=np.linalg.norm(points[:,None,:]-truth[None,:,:],axis=2)
        roles=[o["role"] for o in item["objects"]]
        used=set()
        assigned=["background"]*len(points)
        for j in np.argsort(-np.asarray(candidates[key]["scores"]),kind="stable"):
            close=[i for i in np.argsort(ds[j]) if ds[j,i]<=200]
            hit=next((i for i in close if roles[i]=="ship" and i not in used),None)
            if hit is not None:
                used.add(hit)
                assigned[j]="ship"
            elif any(roles[i]=="ship" for i in close):
                assigned[j]="duplicate"
            elif any(roles[i]=="unknown" for i in close):
                assigned[j]="ignore"
            elif any(roles[i]=="nonship" for i in close):
                assigned[j]="nonship"
        rows[key]=assigned
    return rows


def make_model(checkpoint,source):
    torch.manual_seed(43)
    net=resnet50(weights=None)
    net.conv1=nn.Conv2d(2,64,7,stride=2,padding=3,bias=False)
    nn.init.kaiming_normal_(net.conv1.weight,mode="fan_out",nonlinearity="relu")
    net.fc=nn.Identity()
    if source=="moco":
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=SHA256:
            raise ValueError("Unexpected source checkpoint")
        weights=torch.load(checkpoint,map_location="cpu",weights_only=True)
        net.load_state_dict(weights,strict=True)
    return net.eval().requires_grad_(False).cuda()


def db(path):
    a=np.load(path,allow_pickle=False)
    if a.shape!=(512,512) or not np.isfinite(a).all():
        raise ValueError("Invalid projected amplitude")
    return 20*np.log10(np.abs(a).astype("float32").clip(1.e-8))


def median_offset(images,ids):
    values=[db(images/(idx+".npy"))[4::8,4::8].ravel() for idx in ids]
    return float(np.median(np.concatenate(values)))


def scaled(path,median,std):
    return np.clip((db(path)-median)/(4*std)+.5,0,1)


def regions(box,scale,minimum):
    size=((box[:,2:]-box[:,:2])*scale).clamp_min(minimum)
    center=(box[:,:2]+box[:,2:])/2
    return torch.cat([center-size/2,center+size/2],dim=1).clamp(0,512)


@torch.inference_mode()
def extract(net,ids,proposals,vh,vv,offsets):
    result=[]
    for start in range(0,len(ids),3):
        keys=ids[start:start+3]
        imgs=[];small=[];large=[]
        for idx in keys:
            h=scaled(vh/(idx+".npy"),offsets[1],5.91150917)
            v=scaled(vv/(idx+".npy"),offsets[0],5.25697717) if vv else np.full_like(h,.5)
            imgs.append(torch.from_numpy(np.stack([v,h])))
            box=torch.as_tensor(proposals[idx]["boxes"],device="cuda").float().reshape(-1,4)
            small.append(regions(box,1,16));large.append(regions(box,2,48))
        a=net.maxpool(net.relu(net.bn1(net.conv1(torch.stack(imgs).cuda()))))
        features=[]
        for i,layer in enumerate((net.layer1,net.layer2,net.layer3,net.layer4)):
            a=layer(a)
            core=roi_align(a,small,output_size=1,spatial_scale=1/(4*2**i),sampling_ratio=2,aligned=True).flatten(1)
            features.append(core)
            if i<2:
                context=roi_align(a,large,output_size=1,spatial_scale=1/(4*2**i),sampling_ratio=2,aligned=True).flatten(1)
                features.append(core-context)
        result.append(torch.cat(features,dim=1).cpu().numpy())
    return np.concatenate(result)


def auxiliary(ids,props):
    records=[]
    for idx in ids:
        box=np.asarray(props[idx]["boxes"],dtype=np.float32).reshape(-1,4)
        scores=np.asarray(props[idx]["scores"],dtype=np.float32).clip(1.e-6,1-1.e-6)
        records.append(np.column_stack((np.log(scores/(1-scores)), np.log(np.maximum(box[:,2]-box[:,0],1)),
                                        np.log(np.maximum(box[:,3]-box[:,1],1)))))
    return np.concatenate(records)


def run(a):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    rec=json.loads(a.training_records.read_text())
    p_tr=json.loads(a.training_proposals.read_text())
    p_va=json.loads(a.validation_proposals.read_text())
    ids=sorted(p_tr,key=int)
    vids=sorted(p_va,key=int)
    if len(rec)!=240 or len(ids)!=240 or len(vids)!=311 or set(ids)&set(vids) or len({r["scene"] for r in rec})!=10:
        raise ValueError("Unexpected development partitions")
    if bool(a.vv_train)!=bool(a.vv_val):
        raise ValueError("Require consistent polarization availability")
    role_by_id=training_targets(rec,p_tr)
    roles=np.concatenate([role_by_id[i] for i in ids])
    retain=roles!="ignore"
    roles=roles[retain]
    y=roles=="ship"
    groups=np.where(y,"ship",np.where(roles=="nonship","nonship","other"))
    weight=np.array([{"ship":.50,"nonship":.25,"other":.25}[g]*len(y)/sum(groups==g) for g in np.unique(groups)])
    by_group=dict(zip(np.unique(groups),weight))
    w=np.asarray([by_group[g] for g in groups])
    offsets=[median_offset(a.vv_train,ids) if a.vv_train else None,median_offset(a.vh_train,ids)]
    net=make_model(a.checkpoint,a.backbone)
    x=extract(net,ids,p_tr,a.vh_train,a.vv_train,offsets)[retain]
    aux=auxiliary(ids,p_tr)[retain]
    x=np.column_stack((x,aux))
    mean=x.mean(axis=0,dtype=np.float64).astype("float32")
    std=x.std(axis=0,dtype=np.float64).clip(1.e-4).astype("float32")
    x=(x-mean)/std
    x[:, -3]*=8
    model=LogisticRegression(C=.005,solver="liblinear",max_iter=500,random_state=43)
    model.fit(x,y,sample_weight=w)
    del x
    x=extract(net,vids,p_va,a.vh_val,a.vv_val,offsets)
    x=(np.column_stack((x,auxiliary(vids,p_va)))-mean)/std
    x[:,-3]*=8
    scores=model.predict_proba(x)[:,1]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite validation ranks")
    offset=0
    for idx in vids:
        n=len(p_va[idx]["scores"])
        p_va[idx]["scores"]=scores[offset:offset+n].tolist()
        offset+=n
    if offset!=len(scores):
        raise ValueError("Candidate conservation failure")
    a.out.write_text(json.dumps(p_va),encoding="utf8")
    status={"seed":43,"backbone":a.backbone,"pretraining_sha256":SHA256 if a.backbone=="moco" else None,
            "channels":["VV" if a.vv_train else "VV_source_mean","VH"],"training_median_db":offsets,
            "training_charts":len(ids),"validation_charts":len(vids),"training_proposals":int(len(retain)),
            "training_ignored":int((~retain).sum()),"training_fit_roles":dict(Counter(roles)),
            "validation_fixed_proposals":len(scores),"feature_dimension":int(len(mean)), "sklearn_solver":"liblinear C=0.005",
            "max_gpu_allocated_gb":torch.cuda.max_memory_allocated()/1.e9}
    a.summary.write_text(json.dumps(status,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for opt in ("training-records","training-proposals","validation-proposals","vh-train","vh-val","checkpoint","out","summary"):
        cli.add_argument("--"+opt,type=Path,required=True)
    for opt in ("vv-train","vv-val"):
        cli.add_argument("--"+opt,type=Path)
    cli.add_argument("--backbone",choices=["moco","random"],required=True)
    run(cli.parse_args())
