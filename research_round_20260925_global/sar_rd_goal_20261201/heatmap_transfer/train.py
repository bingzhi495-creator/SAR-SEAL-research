"""Matched-budget two-channel center detection on registered early civil SAR and RD crops."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import time
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.ops.misc import FrozenBatchNorm2d

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
LOCAL = OUT/"private"
DOMAINS = ("focused", "rd")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")


class DecoderStage(nn.Module):
    def __init__(self, skip_channels):
        super().__init__()
        self.skip = nn.Conv2d(skip_channels, 24, 1)
        self.fuse = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1, bias=False),
                                  nn.GroupNorm(6, 24), nn.SiLU())

    def forward(self, low, skip):
        up = F.interpolate(low, size=skip.shape[-2:], mode="nearest")
        return self.fuse(torch.cat([up, self.skip(skip)], dim=1))


class Heatmap(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
        self.encoder = nn.ModuleDict({k:getattr(resnet,k) for k in
                                     ("conv1","bn1","relu","maxpool","layer1","layer2")})
        self.encoder.requires_grad_(False)
        self.low = nn.Sequential(nn.Conv2d(512, 24, 1), nn.SiLU())
        self.mid = DecoderStage(256)
        self.high = DecoderStage(64)
        self.out = nn.Conv2d(24, 2, 1)
        nn.init.normal_(self.out.weight, std=.001)
        nn.init.constant_(self.out.bias, -2.19)
        self.register_buffer("image_mean", torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("image_std", torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self, image):
        enc = self.encoder
        with torch.no_grad():
            x = (image-self.image_mean)/self.image_std
            fine = enc["relu"](enc["bn1"](enc["conv1"](x)))
            mid = enc["layer1"](enc["maxpool"](fine))
            low = enc["layer2"](mid)
        return self.out(self.high(self.mid(self.low(low),mid),fine))


def normalize(path):
    array = np.abs(tifffile.imread(path)) if path.suffix==".tiff" else np.load(path,allow_pickle=False)
    if array.shape!=(512,512) or not np.isfinite(array).all() or array.min()<0:
        raise ValueError("Expected finite, nonnegative registered 512-pixel chart")
    return np.clip(array/max(float(np.percentile(array,99.8)),1e-6),0,1).astype(np.float32)


def targets(row):
    meta = ET.parse(ROOT/("intake_local/full_labels/train/DB_OPENSAR_VD_"+row["id"]+".xml"))
    nodes = meta.findall(".//List_of_ships/Ship")
    if len(nodes)!=len(row["objects"]) or meta.findtext(".//SARProduct")!=row["scene"]:
        raise ValueError("Early source XML row count or acquisition changed")
    heat = np.zeros((2,256,256),np.float32)
    valid = np.ones((1,256,256),bool)
    axis = np.arange(-3,4,dtype=np.float32)
    gaussian = np.exp(-(axis[:,None]**2+axis[None,:]**2)/2)
    for obj,node in zip(row["objects"],nodes):
        x = int(node.findtext("Centroid_Position/Scene_Sample"))-1
        y = int(node.findtext("Centroid_Position/Scene_Line"))-1
        left,top,right,bottom = obj["box"]
        if not (0<=x<512 and 0<=y<512 and left-1<=x<=right+1 and top-1<=y<=bottom+1):
            raise ValueError("XML center disagrees with registered object support")
        if obj["role"]=="unknown":
            x0,y0 = max(0,int(min(left,x-6)//2)),max(0,int(min(top,y-6)//2))
            x1,y1 = min(256,int(max(right,x+6)//2)+1),min(256,int(max(bottom,y+6)//2)+1)
            valid[:,y0:y1,x0:x1] = False
            continue
        ch = {"ship":0,"nonship":1}[obj["role"]]
        if node.findtext("Is_Vessel").strip().lower()!=("true" if ch==0 else "false"):
            raise ValueError("Registered identity and originating XML disagree")
        cx,cy = x//2,y//2
        x0,x1 = max(0,cx-3),min(256,cx+4)
        y0,y1 = max(0,cy-3),min(256,cy+4)
        patch = heat[ch,y0:y1,x0:x1]
        np.maximum(patch,gaussian[y0-cy+3:y1-cy+3,x0-cx+3:x1-cx+3],out=patch)
    return torch.from_numpy(heat), torch.from_numpy(valid)


def focal(logits, target, valid):
    probability = logits.sigmoid()
    pos = target.eq(1)
    neg = (~pos) & valid
    lhs = F.logsigmoid(logits)*(1-probability).square()*pos
    rhs = F.logsigmoid(-logits)*probability.square()*(1-target).pow(4)*neg
    return -(lhs+rhs).sum()/pos.sum().clamp_min(1)


def schedule(rows):
    rng = random.Random(43)
    def shuffle(pool):
        while True:
            rng.shuffle(pool)
            yield from pool
    groups = [shuffle([i for i,r in enumerate(rows) if r["group"]==g]) for g in ("ship","nonship")]
    batches = []
    for _ in range(384):
        ids = [next(g) for g in groups]
        batches.append([(i,rng.random()<.5) for i in ids])
    return batches


def run():
    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing torch CUDA runtime")
    LOCAL.mkdir(exist_ok=True)
    rows = sorted(read(ROOT/"rolling_origin/private/train_records.json"),key=lambda r:int(r["id"]))
    scenes = {r["scene"] for r in rows}
    assert len(rows)==328 and scenes==set(read(ROOT/"rolling_origin/geometry_summary.json")["accepted_products"])
    labels = [targets(r) for r in rows]
    starts = Heatmap()
    path = ROOT.parent/"sar_rd_cv_training_20261201/runs_local/faster_320_s43_dedup/detector.pt"
    weights = torch.load(path,map_location="cpu",weights_only=True)
    starts.encoder.load_state_dict({k:weights["backbone.body."+k] for k in starts.encoder.state_dict()},strict=True)
    del weights
    batches = schedule(rows)
    count = Counter(o["role"] for r in rows for o in r["objects"])
    identities = {(r["scene"],o["event"]) for r in rows for o in r["objects"]}
    assert len(identities)==sum(count.values())
    report = dict(domains={}, seed=43, source="frozen stem/layer1/layer2 of COCO boat to SSDD-only R50; identical decoder seed",
                  acquisitions=sorted(scenes), accepted_paired_charts=len(rows),
                  distinct_charts_seen=len({i for b in batches for i,_ in b}), groups=dict(Counter(r["group"] for r in rows)),
                  reference_points=dict(count), unique_source_events=len(identities), steps_each=384, batch=2,
                  trainable_parameters=sum(p.numel() for p in starts.parameters() if p.requires_grad),
                  frozen_parameters=sum(p.numel() for p in starts.parameters() if not p.requires_grad),
                  cuda=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    for domain in DOMAINS:
        start = time.monotonic()
        images = []
        for r in rows:
            path = (ROOT/"slc_local/train"/("DB_OPENSAR_VD_"+r["id"]+"_SLC_VH.tiff") if domain=="focused"
                    else ROOT/"rolling_origin/private/train_vh"/(r["id"]+".npy"))
            images.append(torch.from_numpy(normalize(path))[None])
        model = deepcopy(starts).cuda().train()
        model.encoder.eval()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
        losses = []
        for k,batch in enumerate(batches):
            fields = []
            for i,flip in batch:
                sample = (images[i],*labels[i])
                fields.append([v.flip([-1]) if flip else v for v in sample])
            a,b,c = (torch.stack(v).cuda() for v in zip(*fields))
            for g in opt.param_groups:
                g["lr"]=(.001 if k<288 else .00025)*min(1.,(k+1)/24)
            opt.zero_grad(set_to_none=True)
            loss = focal(model(a),b,c)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            if (k+1)%64==0:
                print(domain,k+1,round(float(np.mean(losses[-64:])),5),flush=True)
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},LOCAL/(domain+".pt"))
        report["domains"][domain] = dict(per_64_step_mean_loss=[float(np.mean(losses[i:i+64])) for i in range(0,384,64)],
            finite_steps=len(losses),time_s=time.monotonic()-start)
        save(OUT/"training.json",report)
        del images, opt, model


if __name__=="__main__":
    run()
