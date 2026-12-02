"""Independently recompute each logit envelope and fixed/standardized working-point counts."""
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import sys
import argparse
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dense_identity_heads"))
from evaluate_heads import scan,mark,reference_sets,summaries,get,put

def check(data):
    scan.geolibs()
    stored=get(HERE/"pooled.json")
    locks=get(HERE/"thresholds.json")["locks"]
    by_scope=defaultdict(list)
    verified=0;fallback=0
    for day in ("20200824","20200910"):
        sets,aff,inv=reference_sets(day,data)
        with np.load(data/HERE.name/f"features_{day}.npz") as feat:
            for scope,sub in (("full_supported","full"),("external_supported","sub")):
                refs,_=sets[scope]
                original=feat[sub+"_calls"]
                pair=feat[sub+"_seed_logits"];valid=feat[sub+"_valid"]
                keys={(r,c):i for i,(r,c) in enumerate(original[:,1:])}
                assert len(keys)==len(original)
                with np.load(data/HERE.name/f"{day}{'_sub' if sub=='sub' else ''}_calls.npz") as calls:
                    for method in calls:
                        s=calls[method]
                        index=np.array([keys[tuple(rc)] for rc in s[:,1:]])
                        assert len(np.unique(index))==len(original)
                        base=original[index,0]
                        lo=pair[index].min(1);hi=pair[index].max(1)
                        assert ((s[:,0]>=lo)&(s[:,0]<=hi)).all()
                        missing=~valid[index]
                        assert np.array_equal(base[missing],s[missing,0])
                        verified+=len(s);fallback+=int(missing.sum())
                        by_scope[scope,method]+=mark(s,refs,aff,inv)
    snapshot={};nlocked=0
    for (scope,name),rows in by_scope.items():
        s=stored[scope];n=s["ships"];area=s["area_km2"];item=s["models"][name]
        for label,t in locks[name].items():
            if t is None:
                assert item["locked"][label] is None
            else:
                assert Counter(r for sc,r in rows if sc>=t)==Counter(item["locked"][label]["breakdown"])
            nlocked+=1
        ordered=sorted(rows,reverse=True);counts=Counter();ap=0.;hit80=None
        for _,group in groupby(ordered,key=lambda x:x[0]):
            add=Counter(r for _,r in group);counts+=add
            tp=counts['tp'];fp=sum(counts[k] for k in ('duplicate','explicit_nonship','unmatched'))
            ap+=add['tp']/n*tp/max(1,tp+fp)
            if tp*5>=4*n and hit80 is None:
                hit80=counts.copy()
        assert abs(ap-item["ranking"]["ap_step_noninterpolated"])<1e-12
        assert hit80==Counter(item["ranking"]["first_group_at_recall80"]["breakdown"])
        snapshot.setdefault(scope,{})[name]={}
        for key,t in locks['ordinary'].items():
            if t is None:
                continue
            c=Counter(r for sc,r in rows if sc>=t)
            snapshot[scope][name][key]=dict(tp=c['tp'],extra=sum(c[k] for k in ('duplicate','explicit_nonship','unmatched')),breakdown=c)
    put(HERE/"verification.json",dict(working_points_recounted=nlocked,rankings_recounted=len(by_scope),
          candidate_rows_with_independently_verified_bounds_including_baseline_and_scopes=verified,
          verified_fallback_rows_including_baseline_and_scopes=fallback,
          sensitivity_same_original_july_threshold_without_reoptimization=snapshot))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path)
    check(p.parse_args().data)

