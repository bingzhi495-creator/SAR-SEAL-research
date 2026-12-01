"""Use reference-held July sea to lock thresholds, then score the two later historic seas."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import math

import numpy as np

from run import HERE,BASE,EARLY,LATER,SEEDS,ARMS,adapt,prior,retained,split,get,put
from score_polar import mark,summaries,perf,later_score


def july(data):
    prior.scan.geolibs()
    merged = defaultdict(list)
    by_day = {}
    day_marks = {}
    for day in EARLY:
        _, entries, aff, inverse = adapt.read_truth(day,data)
        subset = retained(entries,data/"dense_polar_channels"/day)
        refs = [(k,p) for k,p,r,c in subset if split(day,r,c)=="cal" and adapt.inside(r,c)]
        roles = Counter(k for k,_ in refs)
        area = get(HERE/f"scan_{day}.json")["area_km2"]
        by_day[day] = dict(roles=dict(roles),area_km2=area)
        day_marks[day] = {}
        with np.load(data/HERE.name/f"{day}_calls.npz",allow_pickle=False) as z:
            for key in ARMS:
                marks = mark(z[key],refs,aff,inverse)
                day_marks[day][key] = marks
                merged[key].extend(marks)
    n = sum(r["roles"]["ship"] for r in by_day.values())
    area = sum(r["area_km2"] for r in by_day.values())
    previous = get(BASE/"thresholds.json")
    assert by_day==previous["calibration_dates"] and area==previous["combined_area_km2"] and n==previous["combined_ships"]
    locks = {}; ranking = {}
    for key, values in merged.items():
        values.sort(key=lambda a:-a[0])
        t,_,_ = perf(values,n,area)
        locks[key] = t
        ranking[key] = summaries(values,n,area,t)
    assert locks["position"]==previous["locks"]["aligned"]
    put(HERE/"thresholds.json",dict(locks=locks,by_day=by_day,combined_reference_ships=n,combined_area_km2=area))
    per_date = {}
    for day,fields in day_marks.items():
        subset = by_day[day]
        per_date[day] = {k:summaries(v,subset["roles"]["ship"],subset["area_km2"],locks[k]) for k,v in fields.items()}
    put(HERE/"calibration.json",dict(pooled=ranking,by_day=per_date))


def check_rank(marks,n,summary):
    counts = Counter()
    total = 0.
    crossings = []
    previous_tp = 0
    for i,(value,kind) in enumerate(marks):
        counts[kind]+=1
        if i+1<len(marks) and marks[i+1][0]==value:
            continue
        tp=counts["tp"]
        extras=counts["explicit_nonship"]+counts["unmatched"]+counts["duplicate"]
        total += (tp-previous_tp)/n*tp/max(tp+extras,1)
        previous_tp = tp
        if not crossings and tp>=math.ceil(.8*n):
            crossings.append((tp,extras))
    rank=summary["ranking"]
    gp=rank["first_group_at_recall80"]
    assert np.isclose(total,rank["ap_step_noninterpolated"],atol=1e-12,rtol=0.)
    assert crossings==([] if gp is None else [(gp["tp"],gp["fp"])])
    return 1


def late(data):
    prior.scan.geolibs()
    from grid import common
    tpath = HERE/"thresholds.json"
    locks = get(tpath)["locks"]
    totals = defaultdict(lambda:[0,0.])
    combined = defaultdict(lambda:defaultdict(list))
    report = {}; seed_report = {}; verification = Counter()
    for day in LATER:
        all_refs, old, aff, inv, manifest = later_score.get_refs(day,data/"dense_later_replay"/day)
        forward = common(day)[-2]
        points = []
        for role,p in old:
            a,b,c=p
            lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
            col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
            points.append((role,p,row,col))
        tiles = data/"dense_polar_channels"/day
        joint = [(k,p) for k,p,_,_ in retained(points,tiles)]
        scopes = {"searchable":(joint,get(BASE/f"grid_{day}.json")["area_km2"]),
                  "original":(all_refs,manifest["original_area_km2"])}
        prior_scores = get(BASE/f"scores_{day}.json")
        daily = {}; seed_report[day] = {}; meta = {}
        with np.load(data/HERE.name/f"{day}_calls.npz",allow_pickle=False) as f:
            for scope,(refs,area) in scopes.items():
                counts = Counter(k for k,_ in refs)
                meta[scope] = dict(roles=counts,area_km2=area,integer_extra_budget=int(area//1000))
                assert meta[scope]==prior_scores["scopes"][scope]
                n = counts["ship"]
                totals[scope][0]+=n; totals[scope][1]+=area
                for key in f.files:
                    individual=key not in ARMS
                    if individual and scope=="original":
                        continue
                    marks=mark(f[key],refs,aff,inv)
                    item=summaries(marks,n,area,{} if individual else locks[key])
                    verification["independently_resummed_ap_and_first_recall80"]+=check_rank(marks,n,item)
                    combined[scope][key].extend(marks)
                    if individual:
                        seed_report[day][key]=item["ranking"]
                    else:
                        daily.setdefault(key,{})[scope]=item
                        if key=="position":
                            assert item==prior_scores["models"]["aligned"][scope]
                            verification["exact_archived_supervised_date_scope_results"]+=1
        report[day]=dict(scopes=meta,models=daily)
        put(HERE/f"scores_{day}.json",report[day])
        print(day,"scored",flush=True)
    pooled={}
    for scope,(n,area) in totals.items():
        rows={}
        for key,marks in combined[scope].items():
            marks.sort(key=lambda v:-v[0])
            item=summaries(marks,n,area,locks.get(key,{}))
            verification["independently_resummed_ap_and_first_recall80"]+=check_rank(marks,n,item)
            if key not in ARMS:
                seed_report.setdefault("pooled",{})[key]=item["ranking"]
                continue
            rows[key]=item
            if key=="position":
                assert item==get(BASE/"pooled.json")[scope]["models"]["aligned"]
                verification["exact_archived_supervised_pooled_results"]+=1
            for work,point in item["locked"].items():
                pieces=[report[d]["models"][key][scope]["locked"][work] for d in LATER]
                if point is None:
                    assert all(v is None for v in pieces)
                else:
                    counts=Counter()
                    for obj in pieces:
                        counts.update(obj["breakdown"])
                    assert counts==point["breakdown"] and point["fp"]==sum(counts[k] for k in ("unmatched","duplicate","explicit_nonship"))
                    verification["locked_points_summed_from_per_date"]+=1
        pooled[scope]=dict(ships=n,area_km2=area,models=rows)
    put(HERE/"pooled.json",pooled)
    put(HERE/"seeds.json",seed_report)
    put(HERE/"verification.json",dict(checks=verification,positive_control_parameters_exact=all(
        r["history_aligned_parameter_max_abs_error"]==0 for k,r in get(HERE/"training.json")["fits"].items() if k.startswith("position_")),
        all_four_positive_control_call_sets_exact=all(get(HERE/f"scan_{d}.json")["position_reproduces_archived_calls_exactly"] for d in (*EARLY,*LATER)),
        threshold_file_sha256=hashlib.sha256(tpath.read_bytes()).hexdigest(),formal_confirmation="unscored"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"));p.add_argument("data",type=Path)
    a=p.parse_args()
    july(a.data) if a.stage=="calibrate" else late(a.data)
