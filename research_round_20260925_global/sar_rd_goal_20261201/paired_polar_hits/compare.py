"""Compare detections by source event, independently reconciling published AP and false reports."""
from pathlib import Path
import argparse
from collections import Counter,defaultdict
import importlib.util
import json
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"dense_polar_channels"
spec=importlib.util.spec_from_file_location("source_reference_check",HERE.parent/"length_recall_audit"/"verify.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
ARMS=("vh_copy","aligned")
DAYS=("20200824","20200910")

def read(p):
    return json.loads(p.read_bytes())

def check_domain(day,data):
    v=data/"dense_later_replay"/day
    p=data/SRC.name/day
    vnames=read(v/"grid.json")["files"]
    pnames=read(p/"grid.json")["files"]
    assert set(vnames)==set(pnames)
    for f in vnames:
        with np.load(v/f) as a,np.load(p/f) as b:
            for field in ("core","domain","offset"):
                assert np.array_equal(a[field],b[field])
    return len(vnames)

def ranking(rows,n):
    score=np.array([s for s,_ in rows])
    role=np.array([k for _,k in rows])
    order=np.argsort(-score,kind="stable")
    score,role=score[order],role[order]
    ends=np.flatnonzero(np.r_[score[:-1]!=score[1:],True])
    tp=np.cumsum(role=="tp")[ends]
    fp=np.cumsum((role!="tp") & (role!="ignored"))[ends]
    rec=tp/n
    precision=tp/np.maximum(tp+fp,1)
    first=np.flatnonzero(rec>=.8)
    i=int(first[0]) if first.size else None
    return dict(ap=float(np.dot(np.diff(np.r_[0,rec]),precision)),
                first80_threshold=float(score[ends[i]]) if i is not None else None,
                first80_hits=int(tp[i]) if i is not None else None,
                first80_extra=int(fp[i]) if i is not None else None)

def reconcile_rank(result,prior):
    assert abs(result["ap"]-prior["ap_step_noninterpolated"])<1e-12
    p=prior["first_group_at_recall80"]
    assert result["first80_threshold"]==p["threshold"] and result["first80_hits"]==p["tp"] and result["first80_extra"]==p["fp"]

def table(records):
    out={}
    for key in (*base.BINS,"all"):
        rows=[(vh,both) for cat,vh,both in records if cat==key or key=="all"]
        count=Counter(rows)
        out[key]=dict(events=len(rows),both=count[1,1],vh_only=count[1,0],aligned_only=count[0,1],neither=count[0,0],
                      vh_hits=count[1,1]+count[1,0],aligned_hits=count[1,1]+count[0,1])
    return out

def run(data):
    published=read(SRC/"pooled.json")["searchable"]
    prior=published["models"]
    locks=read(SRC/"thresholds.json")["locks"]
    modes=["cal_recall80","pooled_posthoc_80","cal_best_f1","cal_strict"]
    cuts={k:{**locks[k],"pooled_posthoc_80":prior[k]["ranking"]["first_group_at_recall80"]["threshold"]} for k in ARMS}
    total_roles=defaultdict(list);pool_rows=defaultdict(list);pool_counts=defaultdict(Counter)
    days={}
    for day in DAYS:
        blocks=check_domain(day,data)
        refs,aff,inv=base.reference(day,data)
        refs=[q for q in refs if q[-1]]
        ships={q[0]:q[3] for q in refs if q[2]=="ship"}
        late=read(SRC/("scores_"+day+".json"))
        assert Counter(q[2] for q in refs)==late["scopes"]["searchable"]["roles"]
        per_day={};rank={}
        with np.load(data/SRC.name/(day+"_calls.npz")) as z:
            assoc={k:base.assignments(z[k],refs,aff,inv,-np.inf) for k in ARMS}
        for k in ARMS:
            _,roles=assoc[k]
            total_roles[k].extend(roles)
            rank[k]=ranking(roles,len(ships))
            reconcile_rank(rank[k],late["models"][k]["searchable"]["ranking"])
        for mode in modes:
            hits={};ledgers={}
            for k in ARMS:
                cut=cuts[k][mode]
                if cut is None:
                    ledgers[k]=None
                    continue
                assigned,roles=assoc[k]
                hit={i for i,s in assigned.items() if s>=cut}
                ledger=Counter(role for s,role in roles if s>=cut)
                assert hit.issubset(ships) and len(hit)==ledger["tp"]
                if mode!="pooled_posthoc_80":
                    assert ledger==late["models"][k]["searchable"]["locked"][mode]["breakdown"]
                hits[k]=hit
                ledgers[k]=dict(ledger)
                pool_counts[mode,k].update(ledger)
            grouped=None
            if len(hits)==2:
                records=[(cat,i in hits[ARMS[0]],i in hits[ARMS[1]]) for i,cat in ships.items()]
                grouped=table(records)
                pool_rows[mode].extend(records)
            per_day[mode]=dict(ledgers=ledgers,events_by_length=grouped)
        days[day]=dict(ships=len(ships),area_km2=late["scopes"]["searchable"]["area_km2"],
                       full_common_grid_blocks_checked=blocks,ranking=rank,operating_points=per_day)
    n=sum(r["ships"] for r in days.values())
    assert n==published["ships"] and abs(sum(r["area_km2"] for r in days.values())-published["area_km2"])<1e-8
    cumulative={}
    ranks={k:ranking(total_roles[k],n) for k in ARMS}
    for k in ARMS:reconcile_rank(ranks[k],prior[k]["ranking"])
    for mode in modes:
        ledgers={}
        for k in ARMS:
            if cuts[k][mode] is None:
                ledgers[k]=None
                continue
            p=prior[k]["ranking"]["first_group_at_recall80"] if mode=="pooled_posthoc_80" else prior[k]["locked"][mode]
            counts=pool_counts[mode,k]
            assert counts==p["breakdown"] and counts["tp"]==p["tp"] and sum(counts.values())-counts["tp"]-counts["ignored"]==p["fp"]
            ledgers[k]=dict(counts)
        cumulative[mode]=dict(ledgers=ledgers,events_by_length=table(pool_rows[mode]) if mode in pool_rows else None)
    out=dict(days=days,pooled=dict(ships=n,area_km2=published["area_km2"],ranking=ranks,operating_points=cumulative),
             thresholds=cuts,recomputed_full_ap_and_fp_equal_to_publication=True,
             covers_same_source_events_and_mask=True,development_only=True)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    run(p.parse_args().data)