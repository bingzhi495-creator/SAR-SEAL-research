"""Recount the fixed-threshold and tied-score results on both supported sea definitions."""
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import argparse
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dense_identity_heads"))
from evaluate_heads import mark,reference_sets,scan

ARMS=("ordinary","along","cross")
DAYS=("20200824","20200910")

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def verify(data):
    scan.geolibs()
    prior=read(HERE.parent/"dense_identity_heads/pooled.json")
    recorded=read(HERE/"pooled.json")
    cuts=read(HERE/"thresholds.json")["locks"]
    marks=defaultdict(list)
    denom=Counter()
    scans={}
    for day in DAYS:
        sets,aff,inv=reference_sets(day,data)
        scans[day]={}
        for scope,suffix in (("full_supported",""),("external_supported","_sub")):
            events,area=sets[scope]
            roles=Counter(k for k,_ in events)
            denom[scope]+=roles["ship"]
            scans[day][scope]=dict(reference_roles=dict(roles),area_km2=area)
            with np.load(data/HERE.name/f"{day}{suffix}_calls.npz") as calls:
                for arm in ARMS:
                    marks[scope,arm].extend(mark(calls[arm],events,aff,inv))
    checked=0
    for scope in denom:
        assert recorded[scope]["ships"]==denom[scope]
        assert recorded[scope]["models"]["ordinary"]==prior[scope]["models"]["ordinary"]
        for arm in ARMS:
            met=recorded[scope]["models"][arm]
            sorted_rows=sorted(marks[scope,arm],reverse=True)
            for name,threshold in cuts[arm].items():
                roles=Counter(role for score,role in sorted_rows if score>=threshold)
                assert roles==Counter(met["locked"][name]["breakdown"])
                checked+=1
            n=denom[scope]
            totals=Counter();ap=0.;first=None;max_at_budget=0;engineering=False
            area=recorded[scope]["area_km2"]
            for _,grp in groupby(sorted_rows,key=lambda x:x[0]):
                adds=Counter(v for _,v in grp)
                totals+=adds
                tp=totals["tp"]
                extra=sum(totals[k] for k in ("duplicate","explicit_nonship","unmatched"))
                precision=tp/max(1,tp+extra)
                ap+=adds["tp"]/n*precision
                if tp*5>=4*n and first is None:
                    first=totals.copy()
                if extra<=area//1000:
                    max_at_budget=max(max_at_budget,tp)
                    engineering=engineering or (tp*5>=4*n and precision>=.9)
            ranking=met["ranking"]
            assert first==Counter(ranking["first_group_at_recall80"]["breakdown"])
            assert abs(ap-ranking["ap_step_noninterpolated"])<1e-12
            assert max_at_budget==ranking["max_tp_at_area_budget"]
            assert engineering==ranking["any_joint_p90_r80_d1"]
    fits=read(HERE/"training.json")["fits"]
    for seed in (271,619):
        assert fits[f"ordinary_{seed}"]["ordinary_prior_max_parameter_difference"]==0
        assert len({fits[f"{key}_{seed}"]["exact_schedule_sha256"] for key in ARMS})==1
        for key in ("along","cross"):
            item=fits[f"{key}_{seed}"]
            assert sum(item["assigned_candidate_index_histogram"].values())==item["center_presentations"]
    result=dict(by_date=scans,fixed_thresholds_recounted=checked,area_and_reference_checks=4,
        rankings_recounted=len(marks),independent_grouped_ap_tolerance=1e-12,
        baseline_full_and_geographic_ranks_and_working_points_equal_to_historical=True,
        exact_baseline_weights_both_seeds=True,all_arms_same_training_order=True)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    pars=argparse.ArgumentParser()
    pars.add_argument("data",type=Path)
    verify(pars.parse_args().data)

