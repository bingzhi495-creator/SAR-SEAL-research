"""Independently accumulate all locked points and grouped ranks from archived ordinary candidate lists."""
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dense_identity_heads"))
from evaluate_heads import mark,reference_sets,scan,get,put
ARMS=("ordinary","aligned_rank","rotated_rank")

def check(data):
    scan.geolibs()
    locks=get(HERE/"thresholds.json")["locks"]
    scored=get(HERE/"pooled.json")
    prior=get(HERE.parent/"paired_dense_teacher/pooled.json")
    rows=defaultdict(list)
    areas=Counter();ships=Counter()
    for day in ("20200824","20200910"):
        scopes,aff,inv=reference_sets(day,data)
        for scope,prefix in (("full_supported",""),("external_supported","_sub")):
            refs,area=scopes[scope]
            ships[scope]+=sum(k=="ship" for k,p in refs)
            areas[scope]+=area
            with np.load(data/HERE.name/f"{day}{prefix}_calls.npz") as calls:
                for name in ARMS:
                    rows[scope,name].extend(mark(calls[name],refs,aff,inv))
    locked_checks=0;points={}
    for (scope,arm),values in rows.items():
        n=ships[scope];area=areas[scope]
        assert n==scored[scope]["ships"] and np.isclose(area,scored[scope]["area_km2"])
        item=scored[scope]["models"][arm]
        for k,t in locks[arm].items():
            if t is None:
                assert item["locked"][k] is None
            else:
                got=Counter(role for score,role in values if score>=t)
                assert got==Counter(item["locked"][k]["breakdown"])
            locked_checks+=1
        summed=Counter();ap=0.;match=None;feasible=False
        for _,part in groupby(sorted(values,reverse=True),key=lambda z:z[0]):
            add=Counter(v for _,v in part)
            summed+=add
            hits=summed["tp"];extra=sum(summed[x] for x in ("duplicate","explicit_nonship","unmatched"))
            p=hits/max(1,hits+extra)
            ap+=add["tp"]/n*p
            if hits*5>=4*n:
                if match is None:
                    match=summed.copy()
                feasible|=p>=.9 and extra<=area//1000
        ranked=item["ranking"]
        assert abs(ap-ranked["ap_step_noninterpolated"])<1e-12
        assert match==Counter(ranked["first_group_at_recall80"]["breakdown"])
        assert feasible==ranked["any_joint_p90_r80_d1"]
        points.setdefault(scope,{})[arm]=dict(step_ap=ap,first_80_percent=dict(match),engineering_joint=bool(feasible))
        if arm=="ordinary":
            assert item==prior[scope]["models"][arm]
    fits=get(HERE/"training.json")["fits"]
    for seed in (271,619):
        trio=[fits[f"{k}_{seed}"] for k in ARMS]
        assert len({m["schedule_sha256"] for m in trio})==1
        assert trio[1]["support"]==trio[0]["support"]==trio[2]["support"]
        assert trio[0]["baseline_old_parameter_max_difference"]==0
    put(HERE/"verification.json",dict(independently_counted_thresholds=locked_checks,rankings=len(rows),
        matched_area_and_object_denominators=True,all_training_schedules_and_supervision_support_equal=True,
        original_before_and_after_scores_exact=True,maximum_allowed_ap_error=1e-12,aggregate_checks=points))

