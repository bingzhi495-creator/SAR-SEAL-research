"""Independently sum AP, the first high-recall score group, and frozen cuts from local replay data."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import math
import sys
import numpy as np
from inputs import HERE,ROOT,LATER,adapt,get,put,scan,keys
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import later_score,reference_counts
from evaluate import xyz


def check(rows,n,area,locks,record):
    rows=sorted(rows,key=lambda r:-r[0])
    by_role=Counter()
    ap,best=0.,0
    oracle=None
    for value,group in groupby(rows,key=lambda row:row[0]):
        add=Counter(kind for _,kind in group)
        by_role.update(add)
        tp=by_role["tp"]
        fp=sum(by_role[k] for k in ("explicit_nonship","duplicate","unmatched"))
        ap+=add["tp"]*tp/(n*max(1,tp+fp))
        if fp<=math.floor(area/1000):
            best=max(best,tp)
        if oracle is None and 5*tp>=4*n:
            oracle=(tp,fp,value)
    rank=record["ranking"]
    assert abs(ap-rank["ap_step_noninterpolated"])<1e-12
    assert best==rank["max_tp_at_area_budget"]
    expected=rank["first_group_at_recall80"]
    assert (None if expected is None else (expected["tp"],expected["fp"],expected["threshold"]))==oracle
    for key,threshold in locks.items():
        entry=record["locked"][key]
        if threshold is None:
            assert entry is None
            continue
        counts=Counter(role for score,role in rows if score>=threshold)
        assert counts==Counter(entry["breakdown"])
        assert entry["tp"]==counts["tp"]
        assert entry["fp"]==sum(counts[k] for k in ("explicit_nonship","unmatched","duplicate"))
    return len(rows)


def main(data):
    scan.geolibs()
    locks=get(HERE/"thresholds.json")["locks"]
    combined=defaultdict(list)
    totals=defaultdict(lambda:[0,0.])
    checked=0
    for day in LATER:
        original,admitted,aff,inv,_=later_score.get_refs(day,data/"dense_later_replay"/day)
        report=get(HERE/f"scores_{day}.json")
        for scope,refs in (("original",original),("searchable",admitted)):
            roles=Counter(kind for kind,_ in refs)
            meta=report["scopes"][scope]
            assert roles==meta["roles"]
            n,area=roles["ship"],meta["area_km2"]
            totals[scope][0]+=n
            totals[scope][1]+=area
            with np.load(data/HERE.name/f"{day}_calls.npz") as calls:
                for key in keys():
                    raw=calls[key]
                    labels=reference_counts(xyz(raw,inv,aff),refs)
                    rows=list(zip(raw[:,0],labels))
                    combined[scope,key].extend(rows)
                    check(rows,n,area,locks[key],report["models"][key][scope])
                    checked+=1
    pooled=get(HERE/"pooled.json")
    for (scope,key),rows in combined.items():
        n,area=totals[scope]
        check(rows,n,area,locks[key],pooled[scope]["models"][key])
        checked+=1
    assert checked==36
    put(HERE/"verification.json",dict(recomputed_date_scope_model_or_pooled_combinations=checked,
        matching="independent spatial reference counts",ranking="independent tied-group streaming AP",
        first_80_percent_and_locked_breakdowns_recomputed=True,
        maximum_absolute_patched_full_scan_logit_deviation=max(max(get(HERE/f"scan_{day}.json")[
        "origin_aligned_crop_max_abs_logit_error"].values()) for day in ("20200719","20200724",*LATER)),
        pooled_denominators={key:dict(ships=n,area_km2=a) for key,(n,a) in totals.items()}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
