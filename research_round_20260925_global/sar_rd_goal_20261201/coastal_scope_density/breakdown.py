"""Preserve the full-area benchmark assignment and attribute alarms and reference ships to their own shore bands."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.spatial import cKDTree
from shorelines import HERE,ROOT,LAYERS,REGIONS,scan,areas,load_maps,point_classes
import sys
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import later_score,mark
from score_ground import xyz
from evaluate import xyz as call_xyz

DAYS=("20200824","20200910")
MODELS=("ordinary","peak_power")
CUTS=("cal_strict","cal_recall80")


def ref_xy(events,forward):
    a,b,c=np.asarray([pos for _,pos in events]).T
    return forward.transform(np.rad2deg(np.arctan2(b,a)),np.rad2deg(np.arctan2(c,np.hypot(a,b))))


def ref_bands(events,forward,land):
    c,_=point_classes(land,*ref_xy(events,forward))
    return [REGIONS[i] for i in c]


def author_fields(day,events):
    labels=defaultdict(lambda:defaultdict(set))
    cols={"author_xview3":"xView3_shoreline_distance_from_shore_km",
          "author_global_vector":"global_shoreline_vector_distance_from_shore_km"}
    with (ROOT/"later_acquisitions"/day/"private/source.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            p=tuple(xyz(float(row["detect_lat"]),float(row["detect_lon"])))
            for k,col in cols.items():
                try:v=float(row[col])
                except (ValueError,TypeError):continue
                if np.isfinite(v) and v>=0:
                    labels[p][k].add("nearshore" if v<=2 else "offshore")
    result={}
    for col in cols:
        ans=[]
        for _,p in events:
            bands=labels[tuple(p)][col]
            ans.append(next(iter(bands)) if len(bands)==1 else "missing_or_disagreed")
        result[col]=ans
    return result


def role_counts(events,bands):
    return {name:dict(Counter(k for (k,_),b in zip(events,bands) if b==name)) for name in REGIONS}


def match(events,raw,aff,inv):
    geolocated=call_xyz(raw,inv,aff)
    tree=cKDTree([p for _,p in events])
    used=set();tag=[];matched=[]
    for _,point,_ in geolocated:
        near=sorted(tree.query_ball_point(point,200),key=lambda i:np.linalg.norm(point-events[i][1]))
        ship=next((i for i in near if i not in used and events[i][0]=="ship"),None)
        if ship is not None:
            label,idx="tp",ship;used.add(ship)
        else:
            idx=None;label="unmatched"
            for source,target in (("ship","duplicate"),("uncertain","ignored"),("nonship","explicit_nonship")):
                idx=next((i for i in near if events[i][0]==source),None)
                if idx is not None:
                    label=target;break
        tag.append(label);matched.append(idx)
    assert tag==[k for _,k in mark(raw,events,aff,inv)]
    return tag,matched


def measurements(regions,refs,calls):
    out={}
    for name in REGIONS:
        area=regions[name]
        sh=refs[name].get("ship",0)
        row=calls[name]
        tp=row["alarm_roles"].get("tp",0)
        extra=sum(row["alarm_roles"].get(k,0) for k in ("explicit_nonship","duplicate","unmatched"))
        out[name]=dict(**row,area_km2=area,reference_roles=refs[name],false_negatives=sh-row["matched_ship_references"],
           precision_by_alarm_location=tp/(tp+extra) if tp+extra else None,
           recall_by_reference_location=row["matched_ship_references"]/sh if sh else None,
           benchmark_additional_alarms=extra,benchmark_extras_per_1000_km2=1000*extra/area if area else None)
    return out


def run(day,data):
    maps,aff,forward,inverse,margin=load_maps(day)
    size=areas(day,data,maps,aff)
    orig,refs,aff2,inv,manifest=later_score.get_refs(day,data/"dense_later_replay"/day)
    assert aff==aff2
    kept={(k,tuple(p)) for k,p in refs}
    absent=[(k,p) for k,p in orig if (k,tuple(p)) not in kept]
    src=HERE.parent/"peak_aligned_identity"
    thresholds=scan.read(src/"thresholds.json")["locks"]
    previous=scan.read(src/f"scores_{day}.json")["models"]
    author=author_fields(day,refs)
    ledger={}
    with np.load(data/"peak_aligned_identity"/f"{day}_calls.npz") as f:
        for model in MODELS:
            for cut in CUTS:
                s=thresholds[model][cut]
                if s is None:
                    ledger[model,cut]=None;continue
                raw=f[model];raw=raw[raw[:,0]>=s]
                assert np.all(np.diff(raw[:,0])<=0)
                tags,idx=match(refs,raw,aff,inv)
                expected=previous[model]["full_supported"]["locked"][cut]
                assert Counter(tags)==Counter(expected["breakdown"]) and len(raw)==sum(Counter(tags).values())
                ledger[model,cut]=(raw,tags,idx,expected)
    summaries={}
    for layer,land in maps.items():
        ref=ref_bands(refs,forward,land)
        omitted=ref_bands(absent,forward,land)
        counts=role_counts(refs,ref)
        cross_author={k:dict(Counter(a+"/"+b for a,b in zip(ref,v))) for k,v in author.items()}
        details={}
        for (model,cut),record in ledger.items():
            key=model+"/"+cut
            if record is None:details[key]=None;continue
            raw,tags,idx,expected=record
            coord=aff*(raw[:,2]+.5,raw[:,1]+.5)
            codes,_=point_classes(land,*coord)
            alarms={k:Counter() for k in REGIONS}
            matched_refs=Counter()
            cross=defaultdict(Counter)
            for code,tag,j in zip(codes,tags,idx):
                k=REGIONS[code]
                alarms[k][tag]+=1
                if j is not None:
                    cross[tag][k+"/"+ref[j]]+=1
                if tag=="tp":matched_refs[ref[j]]+=1
            entries={k:dict(alarm_roles=dict(alarms[k]),matched_ship_references=matched_refs[k]) for k in REGIONS}
            vals=measurements(size["maps"][layer]["area_km2"],counts,entries)
            assert sum(v["benchmark_additional_alarms"] for v in vals.values())==expected["fp"]
            assert sum(v["false_negatives"] for v in vals.values())==expected["fn"]
            details[key]=dict(regions=vals,alarm_region_then_reference_region_by_role=dict(cross),whole_check=expected)
        summaries[layer]=dict(reference_roles=counts,nominal_reference_outside_supported_by_region=role_counts(absent,omitted),
                              map_region_then_author_reference_region=cross_author,models=details)
    result=dict(area=size,source_clip_margin_m=margin,layers=summaries,reference_roles_complete_observed=Counter(k for k,_ in refs),
                nominal_reference_roles=Counter(k for k,_ in orig),port_reference_status=None,actual_false_alarm_density=None)
    scan.dump(HERE/f"summary_{day}.json",result)
    print(day,size["total_cells"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("day",choices=DAYS)
    a=p.parse_args();run(a.day,a.data)
