"""Compare paired and within-flight mismatched VV proposals on fixed VH candidates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"polarimetric_rerank"))
from rerank_physics import ap, extract, fit, replace_scores, score, training_targets


def pair_features(vh_boxes, vv):
    a=np.asarray(vh_boxes,dtype=float).reshape(-1,4)
    b=np.asarray(vv["boxes"],dtype=float).reshape(-1,4)
    confidence=np.asarray(vv["scores"],dtype=float)
    if len(confidence)!=len(b):
        raise ValueError("Inconsistent VV outputs")
    out=np.zeros((len(a),5),dtype=float)
    if not len(a) or not len(b):
        return out
    size_a=a[:,2:]-a[:,:2]
    size_b=b[:,2:]-b[:,:2]
    if np.min(size_a)<=0 or np.min(size_b)<=0:
        raise ValueError("Invalid input box")
    area_a=size_a.prod(axis=1)
    area_b=size_b.prod(axis=1)
    sides=np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])
    intersection=np.maximum(sides,0).prod(axis=2)
    iou=intersection/(area_a[:,None]+area_b[None,:]-intersection)
    affinity=iou*confidence[None,:]
    best=affinity.argmax(axis=1)
    row=np.where(affinity[np.arange(len(a)),best]>0)[0]
    col=best[row]
    delta=(b[col,:2]+b[col,2:]-a[row,:2]-a[row,2:])/2
    out[row]=np.column_stack((iou[row,col],confidence[col],affinity[row,col],
                              np.log(area_b[col]/area_a[row]),np.linalg.norm(delta/size_a[row],axis=1)))
    return out


def section(path):
    # Read acquisition headers only; object records come later in these files.
    product=None
    with Path(path).open("rb") as h:
        for _,el in ET.iterparse(h,events=("end",)):
            if el.tag=="SARProduct":
                product=el.text
            if el.tag=="SLCSwath" and product:
                return product,el.text
    raise ValueError("Incomplete acquisition header")


def shuffled_keys(keys, headers):
    groups=defaultdict(list)
    for k in keys:
        groups[section(headers[k])].append(k)
    mapping={}
    for group in groups.values():
        for i,k in enumerate(group):
            mapping[k]=group[(i+1)%len(group)] if len(group)>1 else None
    return mapping


def features(keys, vh, vv, headers, vvroot, vhroot):
    if set(keys)!=set(vv) or set(keys)!=set(vh):
        raise ValueError("Polarization chart membership differs")
    x,valid,owner=extract(keys,vh,vvroot,vhroot)
    mapping=shuffled_keys(keys,headers)
    empty={"boxes":[],"scores":[]}
    matrix={}
    for name,assignment in (("paired",{k:k for k in keys}),("shuffled",mapping)):
        v=np.concatenate([pair_features(vh[k]["boxes"],vv.get(assignment[k],empty)) for k in keys])
        matrix[name]=np.column_stack((x,v))
    matrix["physics"]=x
    return matrix,valid,owner


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")


def run(a):
    rec=read(a.records)
    vh=read(a.vh_train)
    keys=sorted(vh,key=int)
    if len(rec)!=240 or len(keys)!=240 or {r["id"] for r in rec}!=set(keys):
        raise ValueError("Wrong training membership")
    train,valid,owner=features(keys,vh,read(a.vv_train),{r["id"]:r["xml"] for r in rec},
                               a.vv_train_images,a.vh_train_images)
    scene={r["id"]:r["scene"] for r in rec}
    flights=np.array([scene[k] for k in owner])
    assigned=training_targets(rec,vh)
    role=np.concatenate([assigned[k] for k in keys])
    original=np.concatenate([vh[k]["scores"] for k in keys])
    folds={}
    for product in sorted(set(scene.values())):
        held=flights==product
        held_keys=[k for k in keys if scene[k]==product]
        held_rec=[r for r in rec if r["scene"]==product]
        folds[product]={}
        for method,x in train.items():
            scaler,head=fit(x,role,valid&~held)
            ranked=score(x[held],scaler,head,original[held],valid[held])
            folds[product][method]=ap(held_rec,replace_scores(held_keys,vh,ranked))
    if len(folds)!=10:
        raise ValueError("Wrong training flight count")
    averages={m:float(np.mean([f[m] for f in folds.values()])) for m in train}
    selected="paired" if averages["paired"]>=averages["physics"]+.005 else "physics"
    report=dict(train_charts=len(keys),train_candidates=len(owner),train_flight_ap=folds,
                mean_ap=averages,selected=selected,selection_margin=.005)
    write(a.summary,report)
    print("training lock",averages,selected,flush=True)
    val_vh=read(a.vh_val)
    vk=sorted(val_vh,key=int)
    if len(vk)!=311 or set(vk)&set(keys):
        raise ValueError("Unexpected validation membership")
    headers={k:a.val_headers/("DB_OPENSAR_VD_"+k+".xml") for k in vk}
    if {section(p)[0] for p in headers.values()}&set(scene.values()):
        raise ValueError("Acquisition leakage")
    val,ok,_=features(vk,val_vh,read(a.vv_val),headers,a.vv_val_images,a.vh_val_images)
    base=np.concatenate([val_vh[k]["scores"] for k in vk])
    for m,x in train.items():
        s,h=fit(x,role,valid)
        values=score(val[m],s,h,base,ok)
        write(a.private/(m+".json"),replace_scores(vk,val_vh,values))
    report.update(validation_charts=len(vk),validation_candidates=len(base),independent_test_status="unscored")
    write(a.summary,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("records","vh-train","vv-train","vh-val","vv-val","vv-train-images","vh-train-images",
                 "vh-val-images","vv-val-images","val-headers","private","summary"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
