"""Fit paired source classifiers, derive source-only thresholds and scan the fixed Danish grids."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import argparse

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score,roc_auc_score
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/"denmark_source_transfer"
LOCAL=HERE/"private"
sys.path.insert(0,str(BASE))
from model import network, relative, scores, SEEDS
from search import NEW, ring_sum, suppress, domain_geometry, write_json, sha, peak_rss_mib

MODES=("centered","sea_background")
COMBOS=tuple(f"{m}_{c}" for c in ("rd","focused") for m in MODES)
SETTINGS=("low_cap","medium_cap","source_threshold")


def readjson(p):
    return json.loads(p.read_text())


def receipt(net):
    return hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in net.parameters())).hexdigest()


def fit(x,y,scene,weak,wscene,seed,mode):
    torch.manual_seed(seed)
    net=network()
    start_digest=receipt(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    rng=np.random.default_rng(seed)
    extra=np.random.default_rng(seed+800000)
    bucket={s:np.flatnonzero(wscene==s) for s in np.unique(scene)}
    counts=Counter();order=hashlib.sha256()
    for _ in range(192):
        ix=rng.integers(0,len(y),32)
        aug=int(rng.integers(8))
        order.update(np.r_[ix,aug].astype("<i8").tobytes())
        batch=x[ix].copy()
        for p,i in enumerate(ix):
            if y[i]:
                counts["positive"]+=1
                continue
            counts["negative_slots"]+=1
            use_weak=mode=="sea_background" and counts["negative_slots"]%2==0
            if use_weak and len(bucket[scene[i]]):
                batch[p]=weak[extra.choice(bucket[scene[i]])]
                counts["weak_background"]+=1
            else:
                counts["explicit_nonship"]+=1
                counts["unfilled_due_to_absent_background"]+=int(use_weak)
        batch=np.rot90(batch,aug%4,axes=(-2,-1))
        if aug>=4:
            batch=batch[...,::-1]
        pred=net(torch.from_numpy(np.ascontiguousarray(batch[:,None]))).flatten()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,torch.from_numpy(y[ix].astype(np.float32)))
        opt.zero_grad();loss.backward();opt.step()
    return net.eval(),dict(initial_parameters_sha256=start_digest,final_parameters_sha256=receipt(net),
                           sample_and_augmentation_order_sha256=order.hexdigest(),presentations=dict(counts))


def select_threshold(y,s):
    pools=[s[y==k] for k in (0,2)]
    if not all(a.size for a in pools):
        return None
    for t in np.r_[np.unique(s),np.nextafter(s.max(),np.inf,dtype=np.float64)]:
        if all(np.mean(a>=float(t))<=.05 for a in (p.astype(float) for p in pools)):
            return float(t)
    raise AssertionError("Threshold above maximum should suppress all alarms")


def measures(y,s,threshold):
    binary=y==1
    record={"ship":int(binary.sum()),"explicit_nonship":int((y==0).sum()),"weak_background":int((y==2).sum()),
            "auc":float(roc_auc_score(binary,s)) if np.unique(binary).size==2 else None,
            "ap":float(average_precision_score(binary,s)) if np.unique(binary).size==2 else None}
    if threshold is not None:
        selected=s.astype(float)>=threshold
        record["selected"]={n:int(np.sum(selected&(y==k))) for k,n in ((1,"ships"),(0,"explicit_nonships"),(2,"weak_background"))}
    return record


def train():
    ref=np.load(BASE/"private/coarse_source.npz",allow_pickle=False)
    weak=np.load(LOCAL/"weak.npz",allow_pickle=False)
    h=ref["held"];wh=weak["held"]
    x=relative(ref["power"]);w=relative(weak["power"])
    held_x=np.concatenate((x[h],w[wh]))
    y=np.r_[ref["y"][h],np.full(wh.sum(),2)]
    scene=np.r_[ref["scene"][h],weak["scene"][wh]]
    roster=readjson(BASE/"scale.json")["scenes"]
    days=np.array([roster[g]["source_day"] for g in scene])
    unique=np.unique(days)
    assert len(unique)==3
    cal=np.isin(days,unique[:2])
    prior=readjson(BASE/"source.json")
    result={"calibration_days":list(unique[:2]),"independent_source_threshold_day":unique[-1],"models":{}}
    for mode in MODES:
        pred=[];records={}
        for seed in SEEDS:
            net,item=fit(x[~h],ref["y"][~h],ref["scene"][~h],w[~wh],weak["scene"][~wh],seed,mode)
            prev=prior["seed_metrics"][f"true_{seed}"]["training"]
            assert all(item[k]==prev[k] for k in ("initial_parameters_sha256","sample_and_augmentation_order_sha256"))
            records[str(seed)]=item
            torch.save(net.state_dict(),LOCAL/f"{mode}_{seed}.pt")
            pred.append(scores(net,held_x))
        avg=np.mean(pred,axis=0).astype(float)
        t=select_threshold(y[cal],avg[cal])
        out={"fixed_source_threshold":t,"seeds":records, "all_holdout":measures(y,avg,t),
             "calibration":measures(y[cal],avg[cal],t),"last_holdout":measures(y[~cal],avg[~cal],t),
             "original_objects_only":measures(y[y!=2],avg[y!=2],t),
             "ships_vs_weak_only":measures(y[y!=0],avg[y!=0],t)}
        if mode=="centered":
            assert np.isclose(out["original_objects_only"]["auc"],prior["ensemble"]["true"]["source_holdout"]["auroc"],rtol=0,atol=1e-12)
        result["models"][mode]=out
    write_json(HERE/"source.json",result)


def sweep():
    start=time.perf_counter()
    parent=ROOT/"denmark_rd_blind_search";up=ROOT/"denmark_iw3_repeat"
    geom=readjson(parent/"blind_search.json")
    source=readjson(HERE/"source.json")
    nets={}
    for m in MODES:
        nets[m]=[]
        for seed in SEEDS:
            net=network();net.load_state_dict(torch.load(LOCAL/f"{m}_{seed}.pt",weights_only=True,map_location="cpu"))
            nets[m].append(net.eval())
    raw={k:[] for k in COMBOS};n=0
    for g,old in zip(NEW,geom["parts"]):
        cat=readjson(up/f"blind_{g}_120.json")
        assert cat["used_ais"] is False and old["group"]==g==cat["group"]
        for pi,part in enumerate(sorted(cat["parts"],key=lambda p:p["suffix"])):
            with np.load(up/"private"/str(g)/("sea_"+part["suffix"]+".npz"),allow_pickle=False) as a:
                m,rd,fo=a["mask"],a["power"],a["reference"]
                xy=np.full(m.shape+(2,),np.nan);xy[m]=a["xy"]
            valid=m&np.isfinite(rd)&(rd>0)&np.isfinite(fo)&(fo>0)
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3)),border_value=0)&(ring_sum(valid.astype(np.int32))>=100)
            outline,_=domain_geometry(xy,core)
            assert core.sum()==old["parts"][pi]["searched_cells"] and abs(outline.area/1e6-old["parts"][pi]["outline_km2"])<1e-6
            n+=int(core.sum())
            for chan,field in (("rd",rd),("focused",fo)):
                rows,cols=np.nonzero(core)
                windows=np.lib.stride_tricks.sliding_window_view(field,(3,3))
                maps={m:np.full(core.shape,-np.inf) for m in MODES}
                for start_index in range(0,len(rows),16384):
                    r=rows[start_index:start_index+16384];c=cols[start_index:start_index+16384]
                    patch=relative(windows[r-1,c-1])
                    for m in MODES:
                        maps[m][r,c]=np.mean([scores(net,patch) for net in nets[m]],axis=0)
                for m,field_score in maps.items():
                    combo=f"{m}_{chan}"
                    peaks=core&(field_score==ndimage.maximum_filter(field_score,size=3,mode="constant",cval=-np.inf))
                    for r,c in zip(*np.nonzero(peaks)):
                        raw[combo].append((combo,float(field_score[r,c]),g,pi,int(r),int(c),*xy[r,c]))
    assert n==geom["summed_searched_native_cells"]
    caps=geom["low_medium_alarm_caps"];all_points=[];out={}
    for ci,combo in enumerate(COMBOS):
        mode=combo.rsplit("_",1)[0];threshold=source["models"][mode]["fixed_source_threshold"]
        kept=suppress(raw[combo])
        sets=[kept[:cap] for cap in caps]+[[p for p in kept if p[1]>=threshold] if threshold is not None else []]
        out[combo]={"after_nms":len(kept),"counts":{}}
        for si,(name,selection) in enumerate(zip(SETTINGS,sets)):
            out[combo]["counts"][name]=len(selection)
            all_points.extend((ci,si,p[2],p[-2],p[-1]) for p in selection)
    f=LOCAL/"blind.npy"
    np.save(f,np.asarray(all_points,dtype=float).reshape(-1,5),allow_pickle=False)
    write_json(HERE/"blind.json",dict(uses_danish_references=False,retrospective_baselines_known=True,
        local_positions_sha256=sha(f),original_domain_manifest=sha(parent/"blind_search.json"),groups=NEW,
        source_cutoffs={m:source["models"][m]["fixed_source_threshold"] for m in MODES},
        searched_grid_cells=n, exposure_km2=geom["combined_exposure_km2"],alarm_caps=caps,counts=out,
        elapsed_s=round(time.perf_counter()-start,2),peak_rss_mib=peak_rss_mib()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("train","sweep"))
    action=parser.parse_args().step
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if action=="train":
        train()
    else:
        sweep()
