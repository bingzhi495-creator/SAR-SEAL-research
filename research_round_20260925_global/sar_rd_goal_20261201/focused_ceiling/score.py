"""Compare exact reference identities and transfer separately calibrated thresholds in both input domains."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from shapely.geometry import shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT))
from score_ground import curve,geocode,mark_scene,metrics
from validation_miss_audit import diagnose,reference


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def overlap(r,s,universe):
    return dict(both=len(r&s),rd_only=len(r-s),focused_only=len(s-r),neither=len(universe-(r|s)))


def neighborhood(calls,events,ids):
    keys=sorted(ids)
    ship_tree=cKDTree([events[i]["pos"] for i in keys])
    row,col=[],[]
    for i,(_,p,_) in enumerate(calls):
        idx=ship_tree.query_ball_point(p,200)
        row.extend([i]*len(idx))
        col.extend(idx)
    graph=csr_matrix((np.ones(len(row),np.int8),(row,col)),shape=(len(calls),len(keys)))
    matching=maximum_bipartite_matching(graph,perm_type="row")
    return {keys[j] for j in col},int(np.sum(matching!=-1))


def select(points):
    first=next((p for p in points if p["recall"]>=.8),None)
    budget=[p for p in points if p["precision"] is not None and p["precision"]>=.9 and p["fp_per_1000_km2"]<=1]
    strict=max(budget,key=lambda p:(p["recall"],p["threshold"])) if budget else None
    return {k:(v["threshold"] if v else None) for k,v in (("first80",first),("best_budget",strict))}


def evaluate():
    thresholds={}
    output={}
    for day,kind,cap in (("20200706","calibration",68),("20200719","target",364)):
        old=read(ROOT/"rolling_scoring/expanded"/(day+".json"))
        evidence=ROOT/"third_development_footprint/additional"/day/"private"
        signal=ROOT/"third_development_signal/additional"/day/"private"
        pieces={str(f["properties"]["id"]):prep(shape(f["geometry"]))
            for f in read(evidence/"searchable.geojson")["features"]}
        prior=ROOT/"rolling_origin/private"/(kind+"_boxes.json")
        here=OUT/"private"/day/"focused_boxes.json"
        out={"charts":cap,"all_chart_proposals_before_water":{
            k:sum(len(r["scores"]) for r in read(v).values()) for k,v in (("rd",prior),("focused",here))}}
        for coast in ("ne","gshhg"):
            water,=read(evidence/f"water_{coast}.geojson")["features"]
            scene,area=water["properties"]["product"],water["properties"]["area_km2"]
            region={scene:prep(shape(water["geometry"]))}
            events=reference(evidence/"source.csv",region)[scene]
            ids={i for i,e in enumerate(events) if e["role"]=="ship"}
            matching={k:{} for k in ("potential","emitted_ranked","first80","best_budget")}
            result=dict(area_km2=area,roles=dict(Counter(e["role"] for e in events)),domains={})
            for name,path,fmt in (("rd",prior,"projected"),("focused",here,"focused")):
                args=SimpleNamespace(predictions=path,format=fmt,validation=signal/"native",
                    safe=ROOT/"engineering_local/safe_annotations")
                calls=geocode(args,region,pieces,expected_charts=cap).get(scene,[])
                marks,merges=mark_scene([(e["role"],e["pos"]) for e in events],calls)
                series=curve(marks,len(ids),area)
                matched,maximum=neighborhood(calls,events,ids)
                matching["potential"][name]=matched
                associated,_,_=diagnose(events,calls)
                assert len(associated)==series[-1]["tp"] and associated<=matched
                matching["emitted_ranked"][name]=associated
                if day=="20200706" and coast=="ne":
                    thresholds[name]=select(series)
                scores={}
                for key,cut in thresholds[name].items():
                    if cut is None:
                        scores[key]=None
                        continue
                    hits,_,diag=diagnose(events,[c for c in calls if c[0]>=cut])
                    cnt=Counter(k for s,k in marks if s>=cut)
                    scores[key]=metrics(cnt,len(ids),area,cut)
                    assert len(hits)==scores[key]["tp"] and diag["benchmark_categories"]==scores[key]["breakdown"]
                    matching[key][name]=hits
                result["domains"][name]=dict(sea_centers_before_merge=len(calls),cross_chart_merges=merges,
                    ships_with_any_center_200m=len(matched),max_one_to_one_before_merge=maximum,
                    lowest_emitted=series[-1],at_july06_locked_cut=scores)
                if name=="rd":
                    for key,val in scores.items():
                        prior_val=old["coasts"][coast]["models"]["original"][key]
                        assert val == (prior_val["pooled"] if prior_val else None)
            result["reference_identity_overlap"]={key:overlap(z["rd"],z["focused"],ids)
                if z.keys()=={"rd","focused"} else None for key,z in matching.items()}
            subset=matching["potential"]
            result["reference_sources_at_candidate_coverage"]={}
            for name,group in (("both",subset["rd"]&subset["focused"]),("rd_only",subset["rd"]-subset["focused"]),
                ("focused_only",subset["focused"]-subset["rd"]),("neither",ids-(subset["rd"]|subset["focused"]))):
                result["reference_sources_at_candidate_coverage"][name]={field:dict(Counter(events[i][field] for i in group))
                    for field in ("source","confidence","length_m")}
            out[coast]=result
        output[day]=out
    assert thresholds["rd"]==read(ROOT/"rolling_scoring/expanded/july06_locked_thresholds.json")["models"]["original"]
    ans=dict(five_training_acquisitions=True,history_used=False,final_test="unscored",sea_false_alerts="unadjudicated",
        calibration="20200706 Natural Earth only",thresholds=thresholds,days=output)
    (OUT/"result.json").write_text(json.dumps(ans,indent=2)+"\n",encoding="utf8")
    print(thresholds)
    for day,info in output.items():
        for coast in ("ne","gshhg"):
            print(day,coast,info[coast]["reference_identity_overlap"])


if __name__=="__main__":
    evaluate()
