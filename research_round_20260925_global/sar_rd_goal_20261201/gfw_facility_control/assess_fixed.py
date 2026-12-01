"""July calibration and fixed-area historical validation with the original reference rules."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=("base","facility","noise")


def main(data,project,tag,stage):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    old.prior.scan.geolibs()
    from grid import common
    from score_polar import mark,summaries,perf,later_score
    olddir=HERE.parent/"dual_source_control"
    def read(path):return json.loads(path.read_text(encoding="utf8"))
    def put(name,obj):
        (HERE/f"{name}{tag}.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
    totals=defaultdict(lambda:[0,0.])
    all_marks=defaultdict(lambda:defaultdict(list))
    report={}
    july_marks=defaultdict(dict)
    crosschecks=Counter()
    late=stage=="late"
    locks_path=HERE/f"thresholds{tag}.json"
    locks=read(locks_path)["locks"] if late else None
    for day in (old.LATER if late else old.EARLY):
        folder=data/"dense_polar_channels"/day
        if late:
            allrefs,previous,aff,inv,manifest=later_score.get_refs(day,data/"dense_later_replay"/day)
            forward=common(day)[-2]
            points=[]
            for role,p in previous:
                a,b,c=p
                lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
                col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
                points.append((role,p,row,col))
            joint=[(k,p) for k,p,_,_ in old.retained(points,folder)]
            scopes={"searchable":(joint,old.get(old.BASE/f"grid_{day}.json")["area_km2"]),
                    "original":(allrefs,manifest["original_area_km2"])}
        else:
            _,entries,aff,inv=old.adapt.read_truth(day,data)
            previous=old.retained(entries,folder)
            selected=[(k,p) for k,p,r,c in previous if old.split(day,r,c)=="cal" and old.adapt.inside(r,c)]
            scopes={"searchable":(selected,old.get(olddir/f"scan_{day}.json")["area_km2"])}
        report[day]={}
        with np.load(data/HERE.name/f"{day}_scores{tag}.npz") as z:
            for scope,(refs,area) in scopes.items():
                roles=Counter(k for k,_ in refs); n=roles["ship"]
                totals[scope][0]+=n;totals[scope][1]+=area
                scored={}
                for arm in ARMS:
                    vals=mark(z[arm],refs,aff,inv)
                    all_marks[scope][arm].extend(vals)
                    if not late:
                        july_marks[day][arm]=vals
                    if late:
                        item=summaries(vals,n,area,locks[arm])
                        old.check_rank(vals,n,item)
                        scored[arm]=item
                        if arm=="base":
                            prev=read(olddir/f"scores_{day}.json")["models"]["position"][scope]
                            assert item==prev
                            crosschecks["exact_archived_date_scope_scores"]+=1
                report[day][scope]={"roles":roles,"area_km2":area,"models":scored}
    if not late:
        locks={}
    result={}
    for scope,(n,area) in totals.items():
        arms={}
        for arm,rows in all_marks[scope].items():
            rows.sort(key=lambda r:-r[0])
            if not late:
                locks[arm]=perf(rows,n,area)[0]
            item=summaries(rows,n,area,locks[arm])
            old.check_rank(rows,n,item)
            if arm=="base":
                previous=(read(olddir/"pooled.json")[scope]["models"]["position"] if late
                          else read(olddir/"calibration.json")["pooled"]["position"])
                assert item==previous
                crosschecks["exact_archived_pooled_scores"]+=1
            arms[arm]=item
        result[scope]={"ships":n,"area_km2":area,"models":arms}
    if late:
        gate=[]
        for fields in report.values():
            model=fields["searchable"]["models"]
            f,h=[model[k]["ranking"]["first_group_at_recall80"] for k in ("facility","noise")]
            gate.append(f is not None and h is not None and
                        f["breakdown"].get("explicit_nonship",0)<h["breakdown"].get("explicit_nonship",0)
                        and f["fp"]<=h["fp"])
        models=result["searchable"]["models"]
        ap=[models[k]["ranking"]["ap_step_noninterpolated"] for k in ("facility","noise")]
        put("late",dict(dates=report,pooled=result,registered_gate=all(gate) and ap[0]>=ap[1],
                       per_date_gate=dict(zip(old.LATER,gate)),pooled_ap_does_not_fall=ap[0]>=ap[1],
                       independent_rechecks=crosschecks,
                       threshold_sha256=hashlib.sha256(locks_path.read_bytes()).hexdigest()))
    else:
        for day,arms in july_marks.items():
            domain=report[day]["searchable"]
            domain["models"]={key:summaries(rows,domain["roles"]["ship"],domain["area_km2"],locks[key])
                              for key,rows in arms.items()}
        put("thresholds",dict(locks=locks,dates=report,pooled=result,independent_rechecks=crosschecks))
    print(stage,tag,"done",dict(crosschecks),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["cal","late"])
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("--support",choices=["large","small","physical","physical32"],default="large")
    a=p.parse_args()
    main(a.data,a.project,{"large":"","small":"_8","physical":"_physical","physical32":"_physical32"}[a.support],a.stage)
