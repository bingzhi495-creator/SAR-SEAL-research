"""Replay an identical two-date dual-polarization schedule with three source initializations."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent)).resolve()
BASE = Path(os.environ.get("SAR_RD_DENSE_POLAR_ROOT", STUDY/"dense_polar_channels")).resolve()
sys.path.insert(0,str(BASE))
import train_scan as prior
from train_scan import EARLY,LATER,SEEDS,C,CenterModel,adapt,split,get,put,peak_indices,suppress,retained

ARMS = ("position","shift","random")


def schedule(day_counts,seed):
    first, second = day_counts
    rng = np.random.default_rng(seed)
    picks = np.column_stack((rng.choice(len(first),(96,2)),rng.choice(np.flatnonzero(first),(96,2))))
    matched = np.random.default_rng(np.random.SeedSequence([seed,20200724,1]))
    for step in range(96):
        for slot in (1,3):
            expected = first[picks[step,slot]]
            viable = (second>0) if slot==3 else np.ones(len(second),dtype=bool)
            difference = abs(second-expected)
            choices = np.flatnonzero(viable & (difference==difference[viable].min()))
            chosen = matched.choice(choices)
            if second[chosen]!=expected:
                raise ValueError("A center exposure changed")
            picks[step,slot] = len(first)+chosen
    return picks


def init_model(data,arm,seed,torch):
    torch.manual_seed(seed)
    old = CenterModel()
    if arm!="random":
        old.load_state_dict(torch.load(data/"ossdd_dense_detector"/f"{arm}_{seed}.pt",map_location="cpu"))
    net = CenterModel()
    net.load_state_dict(old.state_dict())
    first = old.net[0]
    two = torch.nn.Conv2d(2,first.out_channels,first.kernel_size,padding=first.padding,dilation=first.dilation)
    with torch.no_grad():
        two.weight.copy_(first.weight.repeat(1,2,1,1)*.5)
        two.bias.copy_(first.bias)
    net.net[0] = two
    return old,net


def train(data):
    import torch.nn.functional as F
    torch = adapt.gpu_setup()
    target = data/HERE.name
    target.mkdir(parents=True,exist_ok=True)
    template = data/"dense_polar_channels"
    original = get(BASE/"training.json")["fits"]
    by_day = []
    for day in EARLY:
        with np.load(template/f"{day}_patches.npz",allow_pickle=False) as z:
            by_day.append({k:z[k] for k in ("vh","vv","mask","target")})
    centers = [((a["target"]==1)&a["mask"]).sum((1,2)) for a in by_day]
    arrays = {k:torch.from_numpy(np.concatenate([a[k] for a in by_day])[:,None]).cuda() for k in by_day[0]}
    del by_day
    report = {}
    for seed in SEEDS:
        ids = schedule(centers,seed)
        digest = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        exposures = int(np.concatenate(centers)[ids].sum())
        ref = original[f"aligned_{seed}"]
        assert digest==ref["sample_schedule_sha256"] and exposures==ref["center_exposures"]
        for arm in ARMS:
            old,net = init_model(data,arm,seed,torch)
            old = old.cuda().eval()
            net = net.cuda().train()
            with torch.no_grad():
                probe = arrays["vh"][ids[0]]
                err = float((old(probe)-net(torch.cat((probe,probe),dim=1))).abs().max())
            assert err<3e-5
            opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            losses = []
            for ix in ids:
                inputs = torch.cat([arrays[k][ix] for k in ("vh","vv")],dim=1)
                heat,mask = arrays["target"][ix],arrays["mask"][ix]
                logits = net(inputs)[:,:,C:-C,C:-C]
                p = logits.sigmoid()
                pos = (heat==1)&mask
                loss = (((F.softplus(logits)*p.square()*(1-heat)**4)*mask).sum()
                        +(F.softplus(-logits)*(1-p).square()*pos).sum())/pos.sum().clamp_min(1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            state = net.cpu().state_dict()
            torch.save(state,target/f"{arm}_{seed}.pt")
            diff = None
            if arm=="position":
                archived = torch.load(template/f"aligned_{seed}.pt",map_location="cpu")
                diff = max(float((state[k]-archived[k]).abs().max()) for k in state)
            report[f"{arm}_{seed}"] = dict(duplicate_input_logit_error=err,
                schedule_sha256=digest,center_exposures=exposures,first8=float(np.mean(losses[:8])),
                last8=float(np.mean(losses[-8:])),history_aligned_parameter_max_abs_error=diff)
            print(arm,seed,report[f"{arm}_{seed}"],flush=True)
    put(HERE/"training.json",dict(seeds=SEEDS,target_steps=96,batch_size=4,
        parameters=sum(p.numel() for p in net.parameters()),hardware=torch.cuda.get_device_name(),fits=report))


def scan_day(data,day):
    torch = adapt.gpu_setup()
    output = data/HERE.name
    tiles = data/"dense_polar_channels"/day
    nets = {}
    for arm in ARMS:
        for seed in SEEDS:
            _,m = init_model(data,"random",seed,torch)
            m.load_state_dict(torch.load(output/f"{arm}_{seed}.pt",map_location="cpu"))
            nets[arm,seed] = m.cuda().eval()
    rows = defaultdict(list)
    cells = 0
    for file in get(tiles/"grid.json")["files"]:
        with np.load(tiles/file,allow_pickle=False) as z,torch.inference_mode():
            r0,c0 = z["offset"]; sr,sc,h,w = z["core"]; r,c = r0+sr,c0+sc
            if day in EARLY and split(day,r,c)!="cal":
                continue
            domain = z["domain"]
            mask = np.zeros_like(domain)
            qr,qc = np.ogrid[r:r+h,c:c+w]
            mask[sr:sr+h,sc:sc+w] = domain[sr:sr+h,sc:sc+w] & (adapt.inside(qr,qc) if day in EARLY else True)
            cells += int(mask.sum())
            x = torch.cat([torch.from_numpy(z[k][None,None]).cuda() for k in ("vh","vv")],dim=1)
            for arm in ARMS:
                fields = torch.stack([nets[arm,seed](x) for seed in SEEDS])
                groups = {arm:fields.mean(0)}
                if day in LATER:
                    groups.update({f"{arm}_{s}":f for s,f in zip(SEEDS,fields)})
                for key,f in groups.items():
                    a = f[0,0].cpu().numpy()
                    rr,cc = peak_indices(a,domain)
                    ok = mask[rr,cc]
                    rr,cc = rr[ok],cc[ok]
                    rows[key].append(np.column_stack((a[rr,cc],r0+rr,c0+cc)))
    preds = {}
    for key,tab in rows.items():
        candidates = [("sea",float(v),0,0,int(r),int(c),c*20.,r*20.) for v,r,c in np.concatenate(tab)]
        preds[key] = np.array([(k[1],k[4],k[5]) for k in suppress(candidates)]).reshape(-1,3)
    expected = get(BASE/"admission.json")[day]["cal_cells"] if day in EARLY else get(tiles/"grid.json")["joint_core_cells"]
    assert cells==expected
    archive = data/"dense_polar_channels"/f"{day}_calls.npz"
    with np.load(archive,allow_pickle=False) as z:
        same = np.array_equal(z["aligned"],preds["position"])
    np.savez_compressed(output/f"{day}_calls.npz",**preds)
    put(HERE/f"scan_{day}.json",dict(cells=cells,area_km2=cells*.0004,
        candidates={k:len(v) for k,v in preds.items()},position_reproduces_archived_calls_exactly=same))
    print(day,cells,"position exact",same,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","scan"))
    p.add_argument("data",type=Path)
    p.add_argument("--day",choices=(*EARLY,*LATER))
    a=p.parse_args()
    if a.stage=="train":
        train(a.data)
    elif a.day:
        scan_day(a.data,a.day)
    else:
        p.error("scan requires --day")
