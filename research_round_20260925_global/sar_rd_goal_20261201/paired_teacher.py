"""Paired SLC-teacher/RD-student classification on author-located candidates."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torchvision.models import resnet50


def centered(array, row, col, height, width):
    r, c = int(np.floor(row)) - height // 2, int(np.floor(col)) - width // 2
    if r < 0 or c < 0 or r + height > array.shape[0] or c + width > array.shape[1]:
        return None
    return array[r:r+height, c:c+width]


def scale_power(data):
    db = 10 * np.log10(np.maximum(np.abs(data) ** 2, 1e-20))
    lo, hi = np.percentile(db, (2, 99.5))
    return np.clip((db - lo) / max(hi-lo, 1e-5), 0, 1).astype("float32")


def objects(root, paired, split, events, subset):
    rows, used, counts, patch_ids = [], set(), Counter(), []
    files = {}
    for source in [root / split, root / "publisher_nonship" / split]:
        for item in source.glob("*-vh-*-VD_*_rescaled.npy"):
            files.setdefault(item.name, item)
    for path in sorted(files.values()):
        idx = int(re.search(r"VD_(\d+)_rescaled", path.name)[1])
        if subset is not None and idx not in subset:
            continue
        slc = paired / split / f"DB_OPENSAR_VD_{idx}_SLC_VH.tiff"
        xml_path = path.parent / f"DB_OPENSAR_VD_{idx}.xml"
        if not slc.is_file() or not xml_path.is_file():
            continue
        xml = ET.parse(xml_path)
        scene = xml.findtext("SARData/SARProduct")
        rc = np.load(path, allow_pickle=False)
        image = tifffile.imread(slc)
        if not (np.iscomplexobj(rc) and np.iscomplexobj(image) and rc.shape[1]==image.shape[1]==512):
            raise ValueError("Invalid paired complex signals")
        patch_ids.append(idx)
        for ship in xml.findall(".//List_of_ships/Ship"):
            cls=ship.findtext("Is_Vessel", "").lower().strip()
            if ship.findtext("Confidence","").upper().strip() != "HIGH" or cls not in ("true","false"):
                continue
            counts["eligible_"+cls] += 1
            geo=ship.find("Centroid_Position")
            rcbox=ship.find("BoundingBox_RC_Local")
            if geo is None or rcbox is None:
                counts["missing_geometry_"+cls]+=1
                continue
            key=(scene,round(float(geo.findtext("Latitude")),7),round(float(geo.findtext("Longitude")),7))
            loc = f"{key[1]:.7f},{key[2]:.7f}"
            original = events.get(scene, {}).get(loc)
            if original is None or original["is_vessel"] is None or original["confidence"]!="HIGH":
                counts["unverified_original_"+cls]+=1
                continue
            if original["is_vessel"] != (cls=="true"):
                raise ValueError("Source class conflict")
            if key in used:
                counts["duplicates_"+cls]+=1
                continue
            t=(int(rcbox.findtext("Top")) + int(rcbox.findtext("Bottom"))) / 2
            x=(int(rcbox.findtext("Left")) + int(rcbox.findtext("Right"))) / 2
            patch=centered(rc,t,x,128,48)
            target=centered(image,float(geo.findtext("Scene_Line"))-1,float(geo.findtext("Scene_Sample"))-1,64,64)
            if patch is None or target is None:
                counts["edge_"+cls]+=1
                continue
            rd=np.fft.fftshift(np.fft.fft(patch*np.hanning(128)[:,None],axis=0,norm="ortho"),axes=0)
            rows.append((scene,idx,key,scale_power(rd),scale_power(target),int(cls=="true")))
            used.add(key)
            counts["kept_"+cls]+=1
    if not rows:
        raise ValueError("No paired eligible candidates in "+split)
    return rows, dict(counts), patch_ids


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,16,5,stride=2,padding=2),nn.GroupNorm(4,16),nn.GELU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.GELU(),
            nn.AdaptiveAvgPool2d((4,3)),nn.Flatten(),nn.Linear(384,64),nn.GELU())
        self.cls=nn.Linear(64,1)
        self.proj=nn.Linear(64,64)

    def forward(self,x):
        h=self.encoder(x)
        return self.cls(h).flatten(),self.proj(h)


def main(args):
    torch.set_num_threads(4)
    events=json.loads(args.event_map.read_text(encoding="utf-8"))["events_by_product"]
    subset=json.loads(args.repeat_manifest.read_text(encoding="utf-8"))["splits"] if args.repeat_manifest else {}
    split={s:objects(args.intake,args.focused,s,events,set(subset[s]["patch_ids"]) if s in subset else None) for s in ("train","val")}
    train,val=split["train"][0],split["val"][0]
    if set(v[0] for v in train)&set(v[0] for v in val):
        raise ValueError("Acquisition leakage")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)
    net=resnet50(weights=None)
    state=torch.load(args.teacher,map_location="cpu",weights_only=True)
    k="backbone.body."
    net.load_state_dict({name[len(k):]:v for name,v in state.items() if name.startswith(k)},strict=False)
    if any(k+layer not in state for layer in ("conv1.weight","layer3.0.conv1.weight","layer4.2.conv3.weight")):
        raise ValueError("Missing pretrained backbone layers")
    teacher=nn.Sequential(*list(net.children())[:-2],nn.AdaptiveAvgPool2d(1),nn.Flatten()).to(device).eval()
    proj=torch.randn(2048,64,device=device) / 2048**0.5
    with torch.no_grad():
        features=[]
        for idx in range(0,len(train),32):
            x=torch.from_numpy(np.stack([r[4] for r in train[idx:idx+32]])).to(device)[:,None].repeat(1,3,1,1)
            x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
            features.append(teacher(F.interpolate(x,(128,128),mode="bilinear",align_corners=False))@proj)
        z=torch.cat(features)
        z=F.normalize((z-z.mean(0))/z.std(0,unbiased=False).clamp_min(1e-4),dim=1)
    groups=defaultdict(list)
    for i,r in enumerate(train):
        groups[(r[0],r[-1])].append(i)
    perm=np.arange(len(train))
    rng=np.random.default_rng(17)
    for ids in groups.values():
        a=rng.permutation(ids)
        perm[a]=np.roll(a,1)
    results={}
    y=torch.tensor([r[-1] for r in train],dtype=torch.float32,device=device)
    if len(torch.unique(y))!=2:
        raise ValueError("Training requires both published classes")
    xt=torch.from_numpy(np.stack([r[3] for r in train])).to(device)[:,None]
    xv=torch.from_numpy(np.stack([r[3] for r in val])).to(device)[:,None]
    truth=np.array([r[-1] for r in val])
    for variant in ("RD_only","aligned_SLC_teacher","within_scene_class_shuffle"):
        torch.manual_seed(17)
        model=Student().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        weights=torch.where(y>0,1/y.sum(),1/(len(y)-y.sum()))
        teacher_targets=z[torch.as_tensor(perm,device=device)] if variant.endswith("shuffle") else z
        for _ in range(150):
            sel=torch.multinomial(weights,32,replacement=True)
            logits,embedding=model(xt[sel])
            loss=F.binary_cross_entropy_with_logits(logits,y[sel])
            if variant!="RD_only":
                loss=loss+0.25*(1-F.cosine_similarity(embedding,teacher_targets[sel])).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            scores=model(xv)[0].sigmoid().cpu().numpy()
        results[variant]={"candidate_auc":float(roc_auc_score(truth,scores)) if len(np.unique(truth))==2 else None,
                          "candidate_ap":float(average_precision_score(truth,scores)) if truth.any() else None}
    summary={"seed":17,"updates_per_model":150,"weight":0.25,"classes":"publisher HIGH is_vessel in paired, interior fixed windows",
             "shuffle_changed_fraction":float(np.mean(perm!=np.arange(len(train)))),"results":results,
             "splits":{s:{"counts":v[1],"patch_ids":v[2],"acquisitions":dict(Counter(r[0] for r in v[0]))} for s,v in split.items()},
             "full_area_engineering_detection_status":"unscored"}
    args.out.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"counts":{s:v[1] for s,v in split.items()},"results":results}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("intake","focused","teacher","out","event-map"): p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--repeat-manifest",type=Path)
    main(p.parse_args())
