"""Whole-chart teacher heatmap transfer using measurements and object-free acquisition headers."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import random
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
LOCAL = OUT/"private"
sys.path.insert(0,str(ROOT/"heatmap_transfer"))
from train import Heatmap, normalize, read, save

FOLDERS = ("rolling_origin/private/new_power_vh","power_rd_dual/private/packs_vh_train",
           "third_development_signal/private/packs","third_development_signal/additional/20200514/private/packs")


def source_weights():
    model = Heatmap()
    model.load_state_dict(torch.load(ROOT/"heatmap_transfer/private/focused.pt",map_location="cpu",weights_only=True))
    return model


def pairing(keys):
    admitted = set(read(ROOT/"rolling_origin/geometry_summary.json")["accepted_products"])
    by_stratum = defaultdict(list)
    for i,k in enumerate(keys):
        path = next(p for d in FOLDERS if (p:=ROOT/d/(k+".npz")).is_file())
        with np.load(path,allow_pickle=False) as pack:
            header = ET.fromstring(str(pack["header"].item()))
        if set(n.tag for n in header.iter())!={"metadata","SARData","SARProduct","SLCSwath","ProcessingData",
                "Corner_Coord","SARData_Line","SARData_Sample","Latitude","Longitude"}:
            raise ValueError("Expected acquisition-only metadata")
        scene = header.findtext(".//SARProduct")
        if scene not in admitted:
            raise ValueError("Unexpected acquisition")
        by_axis = [np.fromstring(header.findtext(".//"+tag),sep=" ",dtype=int)
                   for tag in ("SARData_Line","SARData_Sample")]
        y,x = by_axis
        if y.max()-y.min()!=511 or x.max()-x.min()!=511:
            raise ValueError("Unexpected SLC extent")
        by_stratum[(scene,header.findtext(".//SLCSwath"))].append((i,y.min(),y.max(),x.min(),x.max()))
    rng = np.random.default_rng(43)
    shuffled = np.full(len(keys),-1)
    for group in sorted(by_stratum):
        rows = np.array(by_stratum[group])
        ids,y1,y2,x1,x2 = rows.T
        disjoint = ((y2[:,None]<y1)|(y1[:,None]>y2)|(x2[:,None]<x1)|(x1[:,None]>x2))
        cost = rng.random((len(rows),len(rows)))
        cost[~disjoint] = 1e6
        left,right = linear_sum_assignment(cost)
        if np.any(~disjoint[left,right]):
            raise ValueError("A declared stratum lacks a non-overlapping permutation")
        shuffled[ids[left]] = ids[right]
    if set(shuffled)!=set(range(len(keys))) or np.any(shuffled==np.arange(len(keys))):
        raise ValueError("Invalid mismatched roster")
    return shuffled.tolist(),{p.split("_")[5][:8]+"_IW"+s:len(rows) for (p,s),rows in sorted(by_stratum.items())}


def batches(n):
    rng = random.Random(43)
    indices = list(range(n))
    def sweep():
        while True:
            rng.shuffle(indices)
            yield from indices
    pool = sweep()
    return [[(next(pool),rng.random()<.5) for _ in range(2)] for _ in range(384)]


def kd(pred,soft):
    loss = F.smooth_l1_loss(pred,soft,reduction="none").flatten(2)
    hot = soft.flatten(2).topk(328,dim=2).indices
    return .25*loss.mean()+.75*loss.gather(2,hot).mean()


@torch.inference_mode()
def agreement(model,images,targets):
    total = 0.
    for i in range(0,len(images),4):
        n = min(4,len(images)-i)
        total += n*float(kd(model(images[i:i+n].cuda()),targets[i:i+n].cuda()))
    return total/len(images)


def run():
    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    LOCAL.mkdir(exist_ok=True)
    target_folder = ROOT/"rolling_origin/private/train_vh"
    keys = sorted((p.stem for p in target_folder.glob("*.npy")),key=int)
    if len(keys)!=328:
        raise ValueError("Existing early measurement roster changed")
    mismatch,groups = pairing(keys)
    samples = batches(len(keys))
    teacher = source_weights().cuda().eval().requires_grad_(False)
    rd = torch.from_numpy(np.stack([normalize(target_folder/(k+".npy")) for k in keys])[:,None])
    soft = []
    with torch.inference_mode():
        for i in range(0,len(keys),4):
            focus = [normalize(ROOT/"slc_local/train"/("DB_OPENSAR_VD_"+k+"_SLC_VH.tiff")) for k in keys[i:i+4]]
            soft.append(teacher(torch.from_numpy(np.stack(focus)[:,None]).cuda()).clamp(-12,8).cpu())
    targets = torch.cat(soft)
    del soft
    report = dict(teacher="previous five-acquisition supervised focused-only center detector", paired_charts=len(keys),
        different_disjoint_charts_same_stratum=len(mismatch),strata_counts=groups, direct_object_label_fields_read=0,
        teacher_output_channels=2,teacher_grid=[256,256],hot_cells_per_channel=328,charts_per_step=2,steps=384,
        fitted_charts=len({i for batch in samples for i,_ in batch}), seed=43, paired_train_soft_map_loss_initial=agreement(teacher,rd,targets),
        runs={})
    for name,assignment in (("aligned",list(range(len(keys)))),("mismatched",mismatch)):
        model = deepcopy(teacher).train()
        for block in (model.low,model.mid,model.high,model.out):
            block.requires_grad_(True)
        model.encoder.eval()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003,weight_decay=.0001)
        losses = []
        for step,batch in enumerate(samples):
            xx,yy = [],[]
            for i,flip in batch:
                x,y = rd[i],targets[assignment[i]]
                xx.append(x.flip([-1]) if flip else x)
                yy.append(y.flip([-1]) if flip else y)
            x,y = torch.stack(xx).cuda(),torch.stack(yy).cuda()
            for par in opt.param_groups:
                par["lr"]=(.0003 if step<288 else .000075)*min(1.,(step+1)/24)
            opt.zero_grad(set_to_none=True)
            loss = kd(model(x),y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite distillation objective")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        torch.save({key:v.cpu() for key,v in model.state_dict().items()},LOCAL/(name+".pt"))
        report["runs"][name]=dict(per_64_step_mean_loss=[float(np.mean(losses[i:i+64])) for i in range(0,len(losses),64)],
            finite_steps=len(losses),aligned_teacher_grid_train_loss_after=agreement(model.eval(),rd,targets),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        save(OUT/"training.json",report)
        print(name,len(losses),report["runs"][name]["aligned_teacher_grid_train_loss_after"],flush=True)


if __name__=="__main__":
    run()
