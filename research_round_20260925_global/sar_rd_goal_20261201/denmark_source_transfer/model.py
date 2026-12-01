"""Train on admitted historic SAR objects only and score the prespecified full marine grid."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LOCAL=HERE/"private"
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from search import NEW, domain_geometry, peak_rss_mib, ring_sum, sha, suppress, write_json

SEEDS=(11,29,47)
MODES=("true","permuted")
COMBOS=("true_rd","permuted_rd","true_focused","permuted_focused")
SETTINGS=("one_per_100","one_per_20")


def relative(p):
    if not np.all(np.isfinite(p)&(p>0)):
        raise ValueError("Every patch must have nine finite strictly positive powers")
    db=(10*np.log10(p.astype(np.float64)))
    return (np.clip(db-np.median(db,axis=(-2,-1),keepdims=True),-12,12)/12).astype(np.float32)


def network():
    return nn.Sequential(nn.Conv2d(1,8,3),nn.ReLU(),nn.Flatten(),nn.Linear(8,1))


def fit(x,y,g,seed,mode):
    target=y.copy()
    if mode=="permuted":
        draw=np.random.default_rng(seed+100)
        for scene in np.unique(g):
            ids=np.flatnonzero(g==scene)
            target[ids]=y[draw.permutation(ids)]
    torch.manual_seed(seed)
    net=network()
    initial=hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in net.parameters())).hexdigest()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    rng=np.random.default_rng(seed)
    receipt=hashlib.sha256()
    losses=[]
    for _ in range(192):
        idx=rng.integers(0,len(y),32)
        aug=int(rng.integers(8))
        receipt.update(np.r_[idx,aug].astype("<i8").tobytes())
        patch=np.rot90(x[idx],aug%4,axes=(-2,-1))
        if aug>=4:
            patch=patch[...,::-1]
        t=torch.from_numpy(np.ascontiguousarray(patch[:,None]))
        out=net(t).flatten()
        loss=nn.functional.binary_cross_entropy_with_logits(out,torch.from_numpy(target[idx].astype(np.float32)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    audit=dict(initial_parameters_sha256=initial, sample_and_augmentation_order_sha256=receipt.hexdigest(),
               n_changes_to_training_labels=int(np.count_nonzero(y!=target)),
               first16_mean_bce=float(np.mean(losses[:16])),last16_mean_bce=float(np.mean(losses[-16:])))
    return net.eval(),audit


def scores(net,x):
    with torch.inference_mode():
        return torch.sigmoid(net(torch.from_numpy(np.ascontiguousarray(x[:,None]))).flatten()).numpy()


def conditional(y,p):
    return {"ships":int(y.sum()),"nonships":int((y==0).sum()),
            "auroc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            "ap":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None}


def train():
    with np.load(LOCAL/"coarse_source.npz", allow_pickle=False) as d:
        x,y,g,held=relative(d["power"]),d["y"],d["scene"],d["held"]
    report={"seed_metrics":{},"ensemble":{},"fit":conditional(y[~held],np.zeros((~held).sum())),
            "parameters":sum(t.numel() for t in network().parameters())}
    for mode in MODES:
        pred=[]
        for s in SEEDS:
            net,meta=fit(x[~held],y[~held],g[~held],s,mode)
            p=scores(net,x[held])
            pred.append(p)
            report["seed_metrics"][f"{mode}_{s}"]=dict(training=meta,source_holdout=conditional(y[held],p))
            torch.save(net.state_dict(),LOCAL/f"{mode}_{s}.pt")
        ensemble=np.mean(pred,axis=0)
        report["ensemble"][mode]=dict(source_holdout=conditional(y[held],ensemble),
            per_holdout_product=[conditional(y[held][g[held]==i],ensemble[g[held]==i]) for i in np.unique(g[held])])
    for s in SEEDS:
        a,b=(report["seed_metrics"][f"{mode}_{s}"]["training"] for mode in MODES)
        assert all(a[k]==b[k] for k in ("initial_parameters_sha256","sample_and_augmentation_order_sha256"))
    write_json(HERE/"source.json",report)


def inference_nets():
    nets={}
    for mode in MODES:
        nets[mode]=[]
        for seed in SEEDS:
            n=network()
            n.load_state_dict(torch.load(LOCAL/f"{mode}_{seed}.pt",weights_only=True,map_location="cpu"))
            nets[mode].append(n.eval())
    return nets


def score_tile(field,core,nets):
    rows,cols=np.nonzero(core)
    results={mode:np.full(core.shape,-np.inf) for mode in MODES}
    all_patches=np.lib.stride_tricks.sliding_window_view(field,(3,3))
    for offset in range(0,len(rows),16384):
        r,c=rows[offset:offset+16384],cols[offset:offset+16384]
        x=relative(all_patches[r-1,c-1])
        for mode in MODES:
            results[mode][r,c]=np.mean([scores(net,x) for net in nets[mode]],axis=0)
    return results


def sweep():
    start=time.perf_counter()
    inherited=ROOT/"denmark_rd_blind_search"
    up=ROOT/"denmark_iw3_repeat"
    freeze=json.loads((inherited/"blind_search.json").read_text())
    assert freeze["groups"]==NEW and freeze["uses_broadcast"] is False
    caps=freeze["low_medium_alarm_caps"]
    nets=inference_nets()
    local_peaks={c:[] for c in COMBOS}
    num_grid=0
    for group, expected in zip(NEW,freeze["parts"]):
        cat=json.loads((up/f"blind_{group}_120.json").read_text())
        assert cat["group"]==group==expected["group"] and not cat["used_ais"]
        for part_index,part in enumerate(sorted(cat["parts"],key=lambda p:p["suffix"])):
            f=up/"private"/str(group)/("sea_"+part["suffix"]+".npz")
            with np.load(f,allow_pickle=False) as mesh:
                m,rd,fo=mesh["mask"],mesh["power"],mesh["reference"]
                xy=np.full(m.shape+(2,),np.nan)
                xy[m]=mesh["xy"]
            valid=m&np.isfinite(rd)&(rd>0)&np.isfinite(fo)&(fo>0)
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3)),border_value=0)&(ring_sum(valid.astype(np.int32))>=100)
            prev=expected["parts"][part_index]
            assert f.stem.split("_")[-1]==prev["part"] and int(core.sum())==prev["searched_cells"]
            poly,_=domain_geometry(xy,core)
            assert abs(poly.area/1e6-prev["outline_km2"])<1e-6
            num_grid+=int(core.sum())
            for chan,field in (("rd",rd),("focused",fo)):
                for mode,score in score_tile(field,core,nets).items():
                    name=f"{mode}_{chan}"
                    peaks=core&(score==ndimage.maximum_filter(score,size=3,mode="constant",cval=-np.inf))
                    for r,c in zip(*np.nonzero(peaks)):
                        local_peaks[name].append((name,float(score[r,c]),group,part_index,int(r),int(c),*xy[r,c]))
    assert num_grid==freeze["summed_searched_native_cells"]
    private=[]
    summary={}
    for ci,combo in enumerate(COMBOS):
        raw=local_peaks[combo]
        kept=suppress(raw)
        summary[combo]={"eligible_local_peaks":len(raw),"after_global_suppression":len(kept),"settings":{}}
        for si,(setting,cap) in enumerate(zip(SETTINGS,caps)):
            selected=kept[:cap]
            assert len(selected)==cap
            summary[combo]["settings"][setting]=dict(count=len(selected),cutoff_score=selected[-1][1],
                number_tied_at_cutoff=sum(p[1]==selected[-1][1] for p in kept),
                counts_by_burst={str(g):n for g,n in sorted(Counter(p[2] for p in selected).items())})
            private.extend((ci,si,p[2],p[-2],p[-1]) for p in selected)
    array=LOCAL/"blind.npy"
    np.save(array,np.array(private,dtype=float).reshape(-1,5),allow_pickle=False)
    write_json(HERE/"blind.json",dict(uses_danish_references=False,retrospective_prior_search_known=True,
        original_domain_manifest=sha(inherited/"blind_search.json"),local_positions_sha256=sha(array),
        searched_grid_cells=num_grid,area_km2=freeze["combined_exposure_km2"],alarm_caps=caps,
        cohort=NEW, models=summary,sweep_elapsed_s=round(time.perf_counter()-start,2),process_peak_rss_mib=peak_rss_mib()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("train","sweep"))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.step=="train":
        train()
    else:
        sweep()
