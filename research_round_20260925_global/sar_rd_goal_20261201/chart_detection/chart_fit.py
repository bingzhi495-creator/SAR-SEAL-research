"""Full-chart supervised heatmap baseline on all train/val public VH patches."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"weak_ranking"))
from full_scan import nms, annotate_proposals
from weak_rank import build_trunk
from chart_geometry import align_record


def valid_box(obj, shape):
    b = obj["box"]
    return b is not None and 0 <= b[0] <= b[1] < shape[0] and 0 <= b[2] <= b[3] < shape[1]


def target_maps(record, height):
    native = record["native_shape"]
    h = (native[0]+15)//16
    target = np.zeros((height,128),dtype=np.float32)
    weight = np.zeros_like(target)
    domain = record["valid_grid"]
    weight[:h] = domain
    objects = record["objects"]
    has_missing = any(o["center"] is None for o in objects)
    if has_missing:
        weight *= 0
    # Restore explicit label supports inside otherwise uncertain locations below.
    locatable = [o for o in objects if o["center"] is not None]
    def region(o):
        if valid_box(o,native):
            return o["box"]
        t,x = o["center"]
        return [t-32,t+32,x-8,x+8]
    for o in locatable:
        top,bot,left,right = region(o)
        rr = slice(max(0,math.floor(top/16)-1), min(h, math.ceil(bot/16)+2))
        cc = slice(max(0,math.floor((left-2)/4)-1), min(128, math.ceil((right-2)/4)+2))
        if o["is_vessel"] is False and o["confidence"] in ("HIGH","MEDIUM"):
            weight[rr,cc] = 3
    for o in locatable:
        top,bot,left,right = region(o)
        rr = slice(max(0,math.floor(top/16)-1), min(h, math.ceil(bot/16)+2))
        cc = slice(max(0,math.floor((left-2)/4)-1), min(128, math.ceil((right-2)/4)+2))
        if o["is_vessel"] is None or o["confidence"] not in ("HIGH","MEDIUM"):
            weight[rr,cc] = 0
    yy,xx=np.ogrid[:h,:128]
    for o in locatable:
        if o["is_vessel"] is not True or o["confidence"] not in ("HIGH","MEDIUM"):
            continue
        t,x=o["center"]
        cy = min(h-1,max(0,round(t/16)))
        cx = min(127,max(0,round((x-2)/4)))
        if not domain[cy,cx]:
            continue
        blob = np.exp(-0.5*((yy-cy)**2/4.0 + (xx-cx)**2/2.25)).astype(np.float32)
        target[:h] = np.maximum(target[:h],blob)
        weight[cy,cx] = 1
    weight[:h] *= domain
    return target, weight


def read_split(path, training):
    rows = json.loads((path/"index_private.json").read_text())
    geometry = json.loads((path/"geometry_private.json").read_text())
    height = 4*math.ceil(max((r["native_shape"][0]+15)//16 for r in rows)/4)
    xs = np.zeros((len(rows),10,height,128),dtype=np.float16)
    ys, masks = [], []
    with np.load(path/"valid_grid_private.npz",allow_pickle=False) as grids:
        for i,rec in enumerate(rows):
            key=str(rec["patch"])
            align_record(rec,geometry[key])
            x = np.load(path/f"{key}.npy",allow_pickle=False)
            xs[i,:,:x.shape[1]] = x
            rec["valid_grid"] = np.unpackbits(grids[key],axis=1)[:x.shape[1]].astype(bool)
            if training:
                target, weight = target_maps(rec,height)
                ys.append(target); masks.append(weight)
    return (torch.from_numpy(xs),torch.tensor(np.stack(ys)) if training else None,
            torch.tensor(np.stack(masks)) if training else None,rows)


def block(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(4,cout),nn.SiLU(),
                         nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(4,cout),nn.SiLU())


class Heatmap(nn.Module):
    def __init__(self, channels=10):
        super().__init__()
        self.first = block(channels,24)
        self.second = block(24,48)
        self.deep = block(48,64)
        self.up2 = block(112,48)
        self.up1 = block(72,24)
        self.score = nn.Conv2d(24,1,1)
        nn.init.constant_(self.score.bias,-3.0)
    def forward(self,x):
        a = self.first(x)
        b = self.second(F.avg_pool2d(a,2))
        c = self.deep(F.avg_pool2d(b,2))
        d = self.up2(torch.cat([b,F.interpolate(c,size=b.shape[-2:],mode="nearest")],1))
        return self.score(self.up1(torch.cat([a,F.interpolate(d,size=a.shape[-2:],mode="nearest")],1)))[:,0]


class TransferHeatmap(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.trunk=build_trunk(weights,"cpu")[:-2].requires_grad_(False).eval()
        self.project=nn.Sequential(nn.Conv2d(512,16,1,bias=False),nn.GroupNorm(4,16),nn.SiLU())
        self.detector=Heatmap(channels=26)
        self.register_buffer("mean", torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std", torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        with torch.no_grad():
            stripes=torch.stack([x[:,2:5].mean(1),x[:,5:7].mean(1),x[:,7:].mean(1)],1)
            source_input=((stripes.clamp(-2,2)+2)/4-self.mean)/self.std
            features=self.trunk(F.interpolate(source_input,scale_factor=2,mode="bilinear",align_corners=False))
        features=F.interpolate(self.project(features),size=x.shape[-2:],mode="bilinear",align_corners=False)
        return self.detector(torch.cat([x,features],1))


def focal(logits,y,weight):
    yhat = logits.sigmoid()
    positive = (y==1)
    pos = F.softplus(-logits) * (1-yhat).square() * positive
    neg = F.softplus(logits) * yhat.square() * (1-y).pow(4) * (~positive)
    return ((pos+neg)*weight).sum()/positive.sum().clamp_min(1)


def train(data, mode, device, steps, weights=None):
    xs, ys, masks, rows=data
    torch.manual_seed(17)
    gen=torch.Generator().manual_seed(17)
    net=(Heatmap() if weights is None else TransferHeatmap(weights)).to(device)
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001,weight_decay=.001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step: min(1,(step+1)/20)*
        (0.10+.9*(1+math.cos(math.pi*step/steps))/2))
    seen, stream, losses, empty = Counter(), torch.empty(0,dtype=torch.long), [], 0
    for step in range(steps):
        if len(stream)<16:
            stream=torch.cat([stream,torch.randperm(len(rows),generator=gen)])
        ids,stream=stream[:16],stream[16:]
        x=xs[ids].to(device,dtype=torch.float32)
        if mode=="range":
            x[:,2:]=0
        y=ys[ids].to(device); mask=masks[ids].to(device)
        loss = focal(net(x),y,mask)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite heatmap training")
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); sched.step()
        losses.append(float(loss))
        empty += int((y.amax(dim=(1,2))==0).sum().item())
        seen.update(rows[i]["scene"] for i in ids.tolist())
        if (step+1)%128==0:
            print(mode,"update",step+1,"loss",np.mean(losses[-64:]),flush=True)
    return net, {"loss_first64":float(np.mean(losses[:64])),"loss_last64":float(np.mean(losses[-64:])),
                 "draws_by_scene":dict(seen),"draws_without_locatable_high_medium_center":empty}


@torch.inference_mode()
def detect(net, record_images, mode, device):
    xs,_,_,records=record_images
    outputs=[]
    for start in range(0,len(records),16):
        x=xs[start:start+16].to(device, dtype=torch.float32)
        if mode=="range":
            x[:,2:]=0
        maps=net(x).sigmoid().cpu().numpy()
        for j,prob in enumerate(maps):
            rec=records[start+j]
            nrows=(rec["native_shape"][0]+15)//16
            scores=prob[:nrows]
            t,r=np.meshgrid(np.arange(nrows)*16,np.arange(128)*4+2,indexing="ij")
            dom=rec["valid_grid"]
            outputs.append(nms(scores[dom],np.stack([t[dom],r[dom]],1)))
    return outputs


def summarize_events(rows, denominator):
    ranked=sorted(rows,key=lambda row:-row[0])
    positive=set(); false=set(); counts=Counter(); target80=None; best90=None; full=None
    for j,(score,status,ident) in enumerate(ranked,1):
        counts[status]+=1
        if status=="hit":
            positive.add(ident)
        if status=="known_nonship":
            false.add(ident)
        if j<len(ranked) and score==ranked[j][0]:
            continue
        r=len(positive)/len(denominator) if denominator else None
        f=len(positive)/j
        full={"threshold":score,"outputs":j,**dict(counts),"unique_hits":len(positive),"unique_recall":r,
              "unique_hit_fraction_all_outputs":f,"unique_known_nonship":len(false),
              "unique_known_nonship_shore":dict(Counter(o[2] for o in false)),
              "unique_hit_shore":dict(Counter(o[2] for o in positive))}
        if r is not None and r>=.8 and target80 is None:
            target80=full
        if f>=.9 and (best90 is None or (r or 0)>(best90["unique_recall"] or 0)):
            best90=full
    return {"first_at_80_recall":target80,"best_recall_at_90_hit_fraction":best90,"at_max32":full}


def assess(outputs, records, tiers):
    den=defaultdict(set); missing=defaultdict(set); names=defaultdict(list)
    for proposals,record in zip(outputs,records):
        scene=record["scene"]; truth=[]
        for o in record["objects"]:
            ident=(scene,o["id"],o["shore"])
            label="positive" if o["is_vessel"] is True and o["confidence"] in tiers else (
                "nonship" if o["is_vessel"] is False and o["confidence"]=="HIGH" else "uncertain")
            valid=valid_box(o,record["native_shape"]) and o["center"] is not None
            if label=="positive":
                for k in ("all",scene):
                    den[k].add(ident)
                    if not valid:
                        missing[k].add(ident)
            if valid:
                truth.append((o["box"],label,ident))
            elif o["box"] is not None:
                t,b,l,r=o["box"]
                h,w=record["native_shape"]
                if t<=b and l<=r and t<h and l<w and b>=0 and r>=0:
                    truth.append(([max(0,t),min(b,h-1),max(0,l),min(r,w-1)],"uncertain",ident))
            elif o["center"] is not None:
                t,x=o["center"]
                truth.append(([t-32,t+32,x-8,x+8],"uncertain",ident))
        calls=annotate_proposals(proposals,truth)
        names["all"].extend(calls); names[scene].extend(calls)
    return {k:{"unique_gt":len(den[k]),"events_with_missing_box_occurrence":len(missing[k]),
               "curve":summarize_events(v,den[k])} for k,v in names.items()}


def main(args):
    torch.set_num_threads(4)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr=read_split(args.dataset/"train",True); va=read_split(args.dataset/"val",False)
    if len(tr[3])!=2671 or len(va[3])!=311 or len({r["scene"] for r in tr[3]})!=10:
        raise ValueError("Full 10-scene TRAIN and all validation patches are required.")
    if {r["scene"] for r in tr[3]} & {r["scene"] for r in va[3]}:
        raise ValueError("Split leakage")
    args.weights.mkdir(parents=True,exist_ok=True)
    result={"steps":args.steps,"batch":16,"seed":17,"train_chips":len(tr[3]),"val_chips":len(va[3]),
            "train_chips_per_acquisition":dict(Counter(x["scene"] for x in tr[3])),
            "train_chips_without_valid_center":int((tr[1].amax(dim=(1,2))==0).sum()),
            "train_cells_positive":int((tr[1]==1).sum()),
            "train_cells_excluded":int((tr[2]==0).sum()),"train_cells_high_weight_nonship":int((tr[2]==3).sum()),
            "val_source_true_high_medium_box_status":dict(Counter(o['box_status'] for rec in va[3] for o in rec['objects']
                if o['is_vessel'] is True and o['confidence'] in ('HIGH','MEDIUM'))),
            "val_all_source_true_high_medium_center_outside_valid_support":sum(o['center'] is None for rec in va[3] for o in rec['objects']
                if o['is_vessel'] is True and o['confidence'] in ('HIGH','MEDIUM')),
            "engineering_full_search_precision_fp_density":None,"models":{}}
    modes=[("range",None),("rd",None)]
    if args.coco_weights or args.sar_weights:
        if not(args.coco_weights and args.sar_weights):
            raise ValueError("Matched transfer needs both source weights")
        modes=[("rd_coco_r50",args.coco_weights),("rd_ssdd_r50",args.sar_weights)]
    for mode,weights in modes:
        net,progress=train(tr,mode,dev,args.steps,weights)
        net.eval()
        pred=detect(net,va,mode,dev)
        res={"training":progress,"high_medium":assess(pred,va[3],{"HIGH","MEDIUM"}),
             "high":assess(pred,va[3],{"HIGH"})}
        result["models"][mode]=res
        torch.save(net.cpu().state_dict(),args.weights/(mode+".pt"))
        identified=[{"patch":rec["patch"],"scene":rec["scene"],"shape":rec["native_shape"],"calls":calls}
                    for rec,calls in zip(va[3],pred)]
        (args.weights/(mode+"_val_proposals.json")).write_text(json.dumps(identified,separators=(",",":")),encoding="utf8")
        temp=args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8");temp.replace(args.output)
        print(mode,res["high_medium"]["all"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path);p.add_argument("output",type=Path);p.add_argument("weights",type=Path)
    p.add_argument("--steps",type=int,default=768)
    p.add_argument("--coco-weights",type=Path); p.add_argument("--sar-weights",type=Path)
    main(p.parse_args())
