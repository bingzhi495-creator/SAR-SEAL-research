"""Source-only dense center detection on historical public focused VH imagery."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import tifffile
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = (271, 619)
ARMS = ("position", "shift")
RANKERS = (*ARMS, "brightness")
sys.path.insert(0, str(ROOT / "denmark_rd_blind_search"))
from search import suppress

def write(name, obj):
    (HERE/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")

def normalize(db, valid):
    def avg(a):
        return ndimage.uniform_filter(a, size=21, mode="constant", cval=0)
    w = avg(valid.astype("f4"))
    denom = np.maximum(w, 1/441)
    field = np.where(valid, db, 0.).astype("f4")
    mu = avg(field)/denom
    sd = np.sqrt(np.maximum(avg(field*field)/denom-mu*mu, .25))
    z = np.where(valid, np.clip((field-mu)/sd,-6,6),0.)
    return z.astype("f4"), valid & (w*441 >= 99.5)

class CenterModel(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for dilation in (1,1,2,4):
            layers += [nn.Conv2d(channels,12,3,padding=dilation,dilation=dilation), nn.ReLU()]
            channels = 12
        self.net = nn.Sequential(*layers,nn.Conv2d(12,1,1))
        nn.init.constant_(self.net[-1].bias,-3)

    def forward(self,x):
        return self.net(x)

def source(data):
    folder = data/"ossdd_source"
    with np.load(folder/"source.npz", allow_pickle=False) as z:
        cohorts = dict(zip(z["tile_ids"],z["split"]))
    splits, images, centers, targets = [], [], [], []
    skipped = 0
    for tile, split in sorted(cohorts.items()):
        cache = folder/"public_cache"
        image = tifffile.imread(cache/"Chip_VH"/f"Chip_VH_{tile}.tif")
        assert image.shape==(700,700) and np.isfinite(image).all()
        power = np.square(np.maximum(image.astype("f8"),0)).reshape(350,2,350,2).mean((1,3))
        field,usable = normalize(10*np.log10(np.maximum(power,1e-20)),np.ones(power.shape,bool))
        assert usable.all()
        lines=(cache/"Metadata_aabb"/f"Metadata_aabb_{tile}.txt").read_text().splitlines()
        rows=[list(map(int,row.split())) for row in lines[1:] if row.strip()]
        assert len(rows)==int(lines[0]) and all(len(row)==7 for row in rows)
        points=[(y//2,x//2) for *_,x,y in rows if 0<=x<700 and 0<=y<700]
        skipped+=len(rows)-len(points)
        mask=np.zeros(field.shape,bool)
        for r,c in points:
            mask[r,c]=True
        distance=ndimage.distance_transform_edt(~mask) if points else np.full(mask.shape,np.inf)
        splits.append(split)
        images.append(field)
        centers.append(points)
        targets.append(np.exp(-distance**2/(2*1.5**2)).astype("f4"))
    return np.array(splits),np.stack(images),centers,np.stack(targets),skipped

def load_models(cache,device):
    nets={arm:[] for arm in ARMS}
    for arm in ARMS:
        for seed in SEEDS:
            model=CenterModel().to(device)
            model.load_state_dict(torch.load(cache/f"{arm}_{seed}.pt",map_location=device))
            nets[arm].append(model.eval())
    return nets

def infer(x,nets,device):
    with torch.no_grad():
        batch=torch.from_numpy(x[None,None]).to(device)
        out={k:torch.stack([m(batch) for m in group]).mean(dim=0)[0,0].cpu().numpy()
             for k,group in nets.items()}
    out["brightness"]=x
    return out

def peak_indices(field,mask):
    masked=np.where(mask,field,-np.inf)
    peaks=masked==ndimage.maximum_filter(masked,size=9,mode="constant",cval=-np.inf)
    return np.where(mask & peaks)

def source_marks(field,points):
    rr,cc=peak_indices(field,np.ones(field.shape,bool))
    calls=suppress([("tile",float(field[r,c]),0,0,int(r),int(c),float(c)*20,float(r)*20)
                    for r,c in zip(rr,cc)])
    tree=cKDTree(np.asarray(points).reshape(-1,2))
    used,marks=set(),[]
    for call in calls:
        rc=np.array(call[4:6])
        candidates=[i for i in tree.query_ball_point(rc,10) if i not in used]
        if candidates:
            used.add(min(candidates,key=lambda i:(sum((points[i]-rc)**2),i)))
        marks.append((call[1],bool(candidates)))
    return marks

def best_f1(marks,n):
    arr=np.array(sorted(marks,reverse=True))
    end=np.flatnonzero(np.r_[arr[:-1,0]!=arr[1:,0],True])
    tp=np.cumsum(arr[:,1])[end]
    f1=2*tp/(n+end+1)
    j=int(np.argmax(f1))
    i=int(end[j])
    return dict(threshold=float(arr[i,0]),tp=int(tp[j]),fp=i+1-int(tp[j]),references=n,
                precision=float(tp[j]/(i+1)),recall=float(tp[j]/n),f1=float(f1[j]),all_calls=len(marks))

def train(data,cache,device):
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    splits,images,centers,target,skipped=source(data)
    train_ids=np.flatnonzero(splits=="train")
    valid_ids=np.flatnonzero(splits=="holdout")
    assert (len(train_ids),len(valid_ids))==(118,35)
    x=torch.from_numpy(images[:,None]).to(device)
    y=torch.from_numpy(target[:,None]).to(device)
    logs={}
    for seed in SEEDS:
        batches=np.random.default_rng(seed).choice(train_ids,(96,2),replace=True)
        for arm in ARMS:
            torch.manual_seed(seed)
            model=CenterModel().to(device).train()
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
            losses=[]
            for ids in batches:
                heat=y[ids]
                if arm=="shift":
                    heat=torch.roll(heat,(117,131),(-2,-1))
                logit=model(x[ids])
                prob=torch.sigmoid(logit)
                center=heat==1
                neg=F.softplus(logit)*prob**2*(1-heat)**4
                pos=F.softplus(-logit)*(1-prob)**2*center
                loss=(neg.sum()+pos.sum())/center.sum().clamp_min(1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            torch.save(model.state_dict(),cache/f"{arm}_{seed}.pt")
            logs[f"{arm}_{seed}"]=dict(first8_mean=float(np.mean(losses[:8])),last8_mean=float(np.mean(losses[-8:])))
    nets=load_models(cache,device)
    marks={k:[] for k in RANKERS}
    for i in valid_ids:
        for k,field in infer(images[i],nets,device).items():
            marks[k].extend(source_marks(field,centers[i]))
    n=sum(len(centers[i]) for i in valid_ids)
    report=dict(train_tiles=len(train_ids),holdout_tiles=len(valid_ids),
                train_centers=sum(len(centers[i]) for i in train_ids),holdout_centers=n,centers_outside_image=skipped,
                parameters=sum(p.numel() for p in model.parameters()),seeds=SEEDS,updates_per_fit=96,batch_size=2,
                hardware=(torch.cuda.get_device_name() if device.type=="cuda" else "cpu"),
                training=logs,source_held={k:best_f1(v,n) for k,v in marks.items()})
    write("source.json",report)
    print(json.dumps(report),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    data=parser.parse_args().data
    cache=data/"ossdd_dense_detector"
    cache.mkdir(parents=True,exist_ok=True)
    train(data,cache,torch.device("cuda" if torch.cuda.is_available() else "cpu"))

