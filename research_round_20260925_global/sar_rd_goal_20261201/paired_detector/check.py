"""Independent audit of the paired supervision study, using saved July proposals and no training."""
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT))
from chart_prior.experiment import coordinates,project
from validation_miss_audit import reference

MODES=("slc","paired24","paired328")
DATES={"calibration":"20200706","holdout":"20200719"}
FALSE=("duplicate","explicit_nonship","unmatched")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check_training():
    reference_by_scene=read(ROOT/"rolling_origin/supervision.json")["by_product"]
    result={}
    for name,rd_ship,rd_nonship in zip(MODES,(0,16,228),(0,8,100)):
        j=read(OUT/(name+"_fit.json"))
        assert (j["mode"],j["training_charts"],j["selected_unique_training_charts"])==(name,328,328)
        assert (j["steps"],j["seed"],j["batch"],j["trainable_parameters"])==(384,43,2,17844249)
        assert len(j["per_64_step_mean_losses"])==6 and all(map(math.isfinite,j["per_64_step_mean_losses"]))
        assert set(j["per_training_scene"])==set(reference_by_scene) and len(reference_by_scene)==5
        counts=Counter()
        for scene,labels in j["per_training_scene"].items():
            expected=reference_by_scene[scene]
            for role in ("ship","nonship"):
                assert sum(labels.get(d+"_"+role,0) for d in ("slc","rd"))==expected.get("rerank_"+role+"_charts",0)
            counts.update(labels)
        obs=counts["slc_ship"],counts["slc_nonship"],counts["rd_ship"],counts["rd_nonship"]
        assert obs==(228-rd_ship,100-rd_nonship,rd_ship,rd_nonship)
        assert sum(counts.values())==328 and counts["rd_ship"]+counts["rd_nonship"]==j["charts_with_rd_input"]
        result[name]=dict(pool_charts=328,unique_charts_seen=328,ship_charts=228,nonship_charts=100,
            slc_ship=obs[0],slc_nonship=obs[1],rd_ship=obs[2],rd_nonship=obs[3])
    return result


def score_calls(events,eligible):
    """Ranked cross-chart suppression followed by one-to-one matching to the closest unused ship."""
    ordered=sorted(eligible,key=lambda x:-x[1])
    coords=np.array([c[2] for c in ordered]).reshape(-1,3)
    refs=np.array([e["pos"] for e in events]).reshape(-1,3)
    roles=np.array([e["role"] for e in events])
    near_reports=cKDTree(coords).query_ball_tree(cKDTree(coords),r=75)
    near_refs=cKDTree(coords).query_ball_tree(cKDTree(refs),r=200)
    removed=set()
    assigned=set()
    ship_at_call={}
    out=[]
    for i,(ident,score,point,key,_) in enumerate(ordered):
        if i in removed:
            continue
        removed.update(j for j in near_reports[i] if j>i and ordered[j][3]!=key)
        nearby=near_refs[i]
        boats=[n for n in nearby if roles[n]=="ship"]
        open_boats=[n for n in boats if n not in assigned]
        if open_boats:
            win=min(open_boats,key=lambda n:np.linalg.norm(point-refs[n]))
            assigned.add(win)
            ship_at_call[ident]=tuple(refs[win])
            tag="tp"
        elif boats:
            tag="duplicate"
        elif any(roles[n]=="uncertain" for n in nearby):
            tag="ignored"
        elif any(roles[n]=="nonship" for n in nearby):
            tag="explicit_nonship"
        else:
            tag="unmatched"
        out.append((score,tag,ident))
    return out,ship_at_call


def lock(marks,n,area):
    # Candidate groups have descending scores. Equal scores enter together.
    loose=None
    strict=None
    best_hits=-1
    count=Counter()
    for cut,group in itertools.groupby(marks,key=lambda q:q[0]):
        count.update(q[1] for q in group)
        tp=count["tp"]; fp=sum(count[k] for k in FALSE)
        if loose is None and tp*5>=4*n:
            loose=cut
        if tp>best_hits and tp+fp>0 and 10*tp>=9*(tp+fp) and 1000*fp<=area:
            strict,best_hits=cut,tp
    return dict(coverage=loose,strict=strict)


def checkpoint(marks,cut,n,area,record):
    counts=Counter(kind for rank,kind,_ in marks if rank>=cut)
    tp=counts["tp"]
    fp=sum(counts[k] for k in FALSE)
    assert counts==Counter(record["breakdown"])
    assert set(counts)<=set((*FALSE,"tp","ignored"))
    assert (tp,fp,n-tp,cut)==(record["tp"],record["fp"],record["fn"],record["threshold"])
    expected=dict(recall=tp/n,precision=tp/(tp+fp) if tp+fp else None,fp_per_1000_km2=1000*fp/area)
    for k,v in expected.items():
        assert record[k] is None if v is None else math.isclose(v,record[k],rel_tol=1e-12,abs_tol=1e-12)
    return dict(tp=tp,fp=fp,fn=n-tp,unmatched=counts["unmatched"],duplicate=counts["duplicate"],
        explicit_nonship=counts["explicit_nonship"],ignored=counts["ignored"],**expected)


def main():
    training=check_training()
    locks=read(OUT/"thresholds.json")
    chosen={}
    verified={}
    unmatched_by_coast={}
    eligible_by_coast={}
    matched_events_by_coast={}
    totals=Counter()
    for split,date in DATES.items():
        source=read(OUT/(split+".json"))
        scene,folder,pieces,geo=project(date)
        expected_n=68 if split=="calibration" else 364
        assert len(geo)==expected_n
        controls=read(ROOT/"focused_ceiling/result.json")["days"][date]
        day={}
        for name in MODES:
            predictions=read(OUT/"private"/name/(date+".json"))
            assert set(predictions)==set(geo)
            calls=coordinates(geo,boxes=predictions)
            rows={}
            for mask in ("ne","gshhg"):
                water,=read(folder/("water_"+mask+".geojson"))["features"]
                sea=prep(shape(water["geometry"]))
                events=reference(folder/"source.csv",{scene:sea})[scene]
                n=sum(e["role"]=="ship" for e in events)
                area=water["properties"]["area_km2"]
                public=source[name][mask]
                assert n==public["reference_ships"]==controls[mask]["roles"]["ship"]
                assert math.isclose(area,public["area_km2"]) and math.isclose(area,controls[mask]["area_km2"])
                eligible=[(i,*c) for i,c in enumerate(calls) if pieces[c[2]].covers(c[3]) and sea.covers(c[3])]
                marks,ship_at_call=score_calls(events,eligible)
                if split=="calibration" and mask=="ne":
                    chosen[name]=lock(marks,n,area)
                    assert chosen[name]==locks[name]
                assert sum(kind=="tp" for _,kind,_ in marks)==public["all_candidate_tp"]
                check={}
                for point,cut in chosen[name].items():
                    record=public["workpoints"][point]
                    if cut is None:
                        assert record is None
                        totals["preserved_absent_thresholds"]+=1
                        check[point]=None
                        continue
                    check[point]=checkpoint(marks,cut,n,area,record)
                    totals["complete_workpoints"]+=1
                    if (split,name,point)==("holdout","paired328","strict"):
                        unmatched_by_coast[mask]={i for s,k,i in marks if s>=cut and k=="unmatched"}
                        eligible_by_coast[mask]={q[0] for q in eligible if q[1]>=cut}
                        matched_events_by_coast[mask]={ship_at_call[i] for s,k,i in marks if s>=cut and k=="tp"}
                rows[mask]=dict(n=n,area_km2=area,all_emitted_ranked_tp=public["all_candidate_tp"],verified_workpoints=check)
            day[name]=rows
        verified[date]=day
    ne,gh=(unmatched_by_coast[c] for c in ("ne","gshhg"))
    compare=dict(shared_matched_reference_positions=len(matched_events_by_coast["ne"]&matched_events_by_coast["gshhg"]),
        shared_unmatched_candidate_ids=len(ne&gh),ne_unmatched_removed_by_gshhg_footprint=len(ne-eligible_by_coast["gshhg"]),
        gshhg_unmatched_outside_ne_footprint=len(gh-eligible_by_coast["ne"]),ne_only_unmatched=len(ne-gh),gshhg_only_unmatched=len(gh-ne))
    outcome=dict(audit="independent replay from saved proposals; no images, training, or final evaluation",
        training=training,source="identical source initialization by recorded configuration, no weight hashes read",
        cuts_from_july06_ne_only=chosen,verified=verified,workpoint_counts=dict(totals),july19_paired328_strict_water_difference=compare)
    (OUT/"check.json").write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(totals, compare)


if __name__=="__main__":
    main()
