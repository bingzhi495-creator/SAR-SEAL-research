"""Assemble a historical development-only review set from completed strict operating points."""
from collections import Counter
from pathlib import Path
import json
import random
import sys
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import cdist
from shapely.geometry import Point,shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
ADMIN=OUT/"private"
DAY="20200719"
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT))
from chart_prior.experiment import coordinates,project
from paired_detector.check import score_calls
from validation_miss_audit import reference
from score_ground import xyz


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(p,d):
    Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")


def registry():
    signal=ROOT/"third_development_signal/additional"/DAY/"private"
    raw=ROOT/"rolling_origin/private/target_boxes.json"
    entries=[]
    for coast in ("ne","gshhg"):
        def add(label,path,data):
            record=data.get("pooled",data) if data else None
            entries.append((label,coast,path,record))
        extra=read(ROOT/"development_transfer"/f"{DAY}_{coast}.json")
        for mode,path in (("early94",signal/"early.json"),("ssdd",None)):
            add("development_transfer/"+mode,path,extra["models"][mode]["locked_on_previous_two"]["best_budget"])
        for folder,original in (("early_dual_transfer",signal/"early.json"),("rolling_scoring/early",signal/"early.json"),
                ("rolling_scoring/expanded",raw),("fixed_structure_transfer",raw)):
            here=ROOT/folder
            models=read(here/(DAY+".json"))["coasts"][coast]["models"]
            for name,data in models.items():
                path=original if name=="original" else here/"private"/DAY/(name+".json")
                add(folder+"/"+name,path,data["best_budget"])
        for family in ("early","expanded"):
            here=ROOT/"rolling_proposals"/family
            mode=read(here/"selection.json")["chosen"]
            data=read(here/DAY/"scores.json")["cases"][coast]["models"][mode]["best_budget"]
            add("rolling_proposals/"+family+"/"+mode,here/DAY/"private"/(mode+".json"),data)
        for name,data in read(ROOT/"equal_budget_flights/apply.json")[coast].items():
            add("equal_budget_flights/"+name,ROOT/"equal_budget_flights/private"/name/(DAY+".json"),data["workpoints"]["strict"])
        for name,data in read(ROOT/"paired_detector/holdout.json").items():
            add("paired_detector/"+name,ROOT/"paired_detector/private"/name/(DAY+".json"),data[coast]["workpoints"]["strict"])
        for name,path in (("rd",raw),("focused",ROOT/"focused_ceiling/private"/DAY/"focused_boxes.json")):
            score=read(ROOT/"focused_ceiling/result.json")["days"][DAY][coast]["domains"][name]["at_july06_locked_cut"]["best_budget"]
            add("focused_ceiling/"+name,path,score)
    return entries


def geographic(pos):
    x,y,z=pos
    return [float(np.degrees(np.arctan2(y,x))),float(np.degrees(np.arctan2(z,np.hypot(x,y))))]


def groups_of_alerts(flat):
    points=sorted(flat,key=lambda xy:tuple(xy))
    pos=np.array([xyz(y,x) for x,y in points])
    labels=fcluster(linkage(pos,method="complete"),t=75,criterion="distance") if len(points)>1 else [1]*len(points)
    out=[]
    for group in sorted(set(labels)):
        idx=np.flatnonzero(np.asarray(labels)==group)
        dist=cdist(pos[idx],pos[idx])
        center=points[idx[np.argmin(dist.sum(axis=1))]]
        assert np.max(dist)<=75+1e-6
        out.append(dict(role="unmatched",lonlat=list(center),max_member_separation_m=float(dist.max()),
            members=[dict(lonlat=list(points[i]),conditions=flat[points[i]]) for i in idx]))
    return out


def run():
    ADMIN.mkdir(parents=True,exist_ok=True)
    scene,evidence,pieces,geo=project(DAY)
    assert len(geo)==364
    seas={m:prep(shape(read(evidence/f"water_{m}.geojson")["features"][0]["geometry"])) for m in ("ne","gshhg")}
    events={m:reference(evidence/"source.csv",{scene:p})[scene] for m,p in seas.items()}
    flat={}; source_report={}; memo={}; possible=[]
    for name,coast,path,record in registry():
        table=source_report.setdefault(name,{})
        if record is None:
            table[coast]=dict(status="strict threshold unavailable",unmatched=None)
            continue
        n=record["breakdown"].get("unmatched",0)
        table[coast]=dict(status="locked and scored",threshold=record["threshold"],unmatched=n)
        if path is None:
            assert n==0
            continue
        cache_key=(path.resolve(),record["threshold"],coast)
        if cache_key not in memo:
            pred=read(path); assert len(pred)==364 and set(pred)==set(geo)
            cutoff=record["threshold"]
            cut={k:dict(boxes=[b for b,s in zip(v["boxes"],v["scores"]) if s>=cutoff],
                scores=[s for s in v["scores"] if s>=cutoff]) for k,v in pred.items()}
            calls=coordinates(geo,boxes=cut)
            subset=[(i,*c) for i,c in enumerate(calls) if pieces[c[2]].covers(c[3]) and seas[coast].covers(c[3])]
            marks,_=score_calls(events[coast],subset)
            memo[cache_key]=(calls,subset,marks)
        calls,subset,marks=memo[cache_key]
        assert Counter(k for _,k,_ in marks)==Counter(record["breakdown"]),name
        for _,kind,i in marks:
            if kind=="unmatched":
                xy=tuple(calls[i][3].coords[0])
                flat.setdefault(xy,[]).append(dict(model=name,mask=coast,chart=calls[i][2]))
        # A retrospective filter which only removes centers can expose a formerly suppressed unmatched
        # point only if the original candidate was already distant from every registry class.
        if (name,coast)==("early_dual_transfer/dual","ne"):
            ref=np.array([e["pos"] for e in events[coast]])
            possible=[(c[4].x,c[4].y) for c in subset if np.min(np.linalg.norm(ref-c[2],axis=1))>200]
    mask_conditions=read(ROOT/"coast_reference_audit/fixed_masks.json")["by_date"][DAY]
    assert all(xy in flat for xy in possible)
    for label,r in mask_conditions.items():
        ref=r["best_budget"]
        source_report["coast_reference_audit/"+label]={"ne":dict(status="retrospective filter; every possible unmatched already included",
            threshold=ref["threshold"],unmatched=ref["breakdown"].get("unmatched",0))}
    clustered=groups_of_alerts(flat)
    rng=random.Random(7121907)
    ref_all={}
    for m in seas:
        for e in events[m]:
            k=tuple(e["pos"])
            if k in ref_all:
                assert ref_all[k]["role"]==e["role"]
            ref_all[k]=e
    choices=[e for e in ref_all.values() if e["role"] in ("ship","nonship")]
    choices.sort(key=lambda e:tuple(e["pos"])); rng.shuffle(choices)
    used=[xyz(y,x) for x,y in flat]
    controls=[]; strata={}
    for role in ("ship","nonship"):
        for confidence in ("HIGH","MEDIUM"):
            n=0
            for e in choices:
                if e["role"]!=role or e["confidence"]!=confidence:continue
                if any(np.linalg.norm(ref-e["pos"])<600 for ref in used):continue
                lonlat=geographic(e["pos"])
                point=Point(*lonlat)
                if not any(poly.covers(point) for poly in pieces.values()):continue
                used.append(e["pos"])
                controls.append(dict(role="control_"+role,confidence=confidence,lonlat=lonlat,
                    reference_source=e["source"]))
                n+=1
                if n==4:break
            strata[role+"_"+confidence]=n
    assert len(controls)==16, "Need document a replacement stratum before rendering"
    cases=clustered+controls
    save(ADMIN/"selected.json",dict(product=scene,cases=cases))
    occurrences=sum(len(v) for v in flat.values())
    report=dict(date=DAY,charts=364,condition_counts=source_report,reference_ships_by_coast={m:sum(e["role"]=="ship" for e in ev) for m,ev in events.items()},
        condition_mask_unmatched_entries_before_repeated_model_or_map_removal=occurrences,
        exact_unique_unmatched_positions=len(flat),unmatched_groups_after_75m_complete_linkage=len(clustered),
        max_group_diameter_m=max(z["max_member_separation_m"] for z in clustered),controls=strata,total_review_items=len(cases),
        excluded_conditions=["paired_distillation: July 6 only","chart_prior: no qualifying strict point",
            "post-hoc score sweeps and permissive workpoints excluded","three final orbits untouched"],
        source="OpenSAR public historical development imagery; no individual imagery or task rows for publication",
        independent_readers_completed=0)
    save(OUT/"intake.json",report)
    print(len(flat),len(clustered),strata,len(cases))


if __name__=="__main__":
    run()
