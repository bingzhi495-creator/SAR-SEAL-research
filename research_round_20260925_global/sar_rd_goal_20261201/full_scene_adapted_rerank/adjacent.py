"""Refit the earlier calibration only after a label-free VH-only neighboring-chart support audit."""
import argparse
from collections import Counter
import numpy as np
import torch
from windows import CAL,TEST,DATA,HERE,ROOT,READ,WRITE,adapt,curve,fixed,get_truth,map_scope,mark_scene,select,summarize
from rerank import METHODS,scores,train_fusion,apply_fusion,coverage,training_rows


def run(day,partial=False):
    tag="partial" if partial else "adjacent"
    suffix="partial" if partial else "neighbor"
    path=HERE/f"{tag}_calibration.json"
    if day==TEST and not path.exists():
        raise ValueError("Earlier VH-only support calibration is required")
    primary=READ(HERE/"calibration.json")
    with np.load(DATA/(day+".npz")) as orig:
        q={k:orig[k] for k in orig.files}
    with np.load(DATA/(day+f"_{suffix}.npz")) as extra:
        ix,rank=extra["ix"],extra["rank"]
    assert len(ix)==len(np.unique(ix)) and not q["support"][ix].any()
    q["support"][ix]=3
    q["rank"][ix]=rank
    nets={}
    for name in ("true","random"):
        nets[name]=[]
        for sd in adapt.SEEDS:
            p=DATA/f"{name}_early_rd_{sd}.pt"
            assert adapt.sha(p)==primary["weight_hashes"][p.name]
            net=adapt.Net()
            net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
            nets[name].append(net)
    sc=scores(q,nets)
    events=get_truth(day)
    _,_,area=map_scope(day)
    n=sum(k=="ship" for k,_ in events)
    if day==CAL:
        lock=dict(fusion=train_fusion(events,q,sc),thresholds={},primary_lock_sha256=adapt.sha(HERE/"calibration.json"))
    else:
        lock=READ(path)
        assert lock["primary_lock_sha256"]==adapt.sha(HERE/"calibration.json")
    sc["fusion"]=apply_fusion(q,sc,lock["fusion"])
    info=dict(supplementary_measured=len(ix),measured_total=int((q["support"]>0).sum()),fallback=int((q["support"]==0).sum()),
              coverage=coverage(events,q),methods={})
    if partial:
        info["coverage"]["any_measured_window"]=info["coverage"].pop("measured_full")
    for name in METHODS:
        p=sc[name]
        marked=training_rows(events,{**q,"base":p})
        marks=[(p[i],k) for i,k in marked]
        points=curve(marks,n,area)
        if day==CAL:
            selection=select(points)
            lock["thresholds"][name]={k:selection[k] for k in ("strict","first80")}
        cuts=lock["thresholds"][name]
        m=dict(interpolated_AP=summarize(marks,n,area)["interpolated_ap"],all_candidates=points[-1],
               operating_points={k:fixed(marks,n,area,t) for k,t in cuts.items()})
        m["source_at_locked_point"]={}
        for key,cut in cuts.items():
            if cut is None:
                m["source_at_locked_point"][key]=None
                continue
            selected=[(i,k) for i,k in marked if p[i]>=cut]
            m["source_at_locked_point"][key]={source:dict(Counter(k for i,k in selected if bool(q["support"][i])==flag))
                for source,flag in (("measured",True),("original_fallback",False))}
        mask=q["support"]>0
        s,_=mark_scene(events,list(zip(p[mask],q["pos"][mask],q["tile"][mask])))
        m["measured_only_full_reference_AP"]=summarize(s,n,area)["interpolated_ap"]
        info["methods"][name]=m
    if day==CAL:
        WRITE(path,lock)
    info["lock_sha256"]=adapt.sha(path)
    WRITE(HERE/f"{tag}_{day}.json",info)
    print(day,info["measured_total"],[(k,round(m["interpolated_AP"],4),[(x,v["tp"],v["fp"]) for x,v in m["operating_points"].items() if v]) for k,m in info["methods"].items()])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day",choices=(CAL,TEST))
    parser.add_argument("--partial",action="store_true")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args=parser.parse_args()
    run(args.day,args.partial)

