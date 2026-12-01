"""Historical calibration, full and geographically separated holdouts on identical peak banks."""
import argparse
from collections import Counter,defaultdict
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
from context import HERE,EARLY,LATE,get,out
from fit import ARMS


def main(data,project,stage):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    old.prior.scan.geolibs()
    from assess import mark,summaries,perf,reference_sets
    from grid import common
    late=stage=="late"
    archive=HERE.parent/"dual_source_control";geo=HERE.parent/"paired_rd_external_water"
    locks=get(HERE/"thresholds.json")["locks"] if late else {}
    merge=defaultdict(lambda:defaultdict(list));totals=defaultdict(lambda:[0,0.])
    daily={}; refsinfo={}; nh=0
    dailymarks=defaultdict(dict)
    for day in (LATE if late else EARLY):
        tiles=data/"dense_polar_channels"/day
        if not late:
            _,entries,aff,inv=old.adapt.read_truth(day,data)
            kept=old.retained(entries,tiles)
            refs=[(k,p) for k,p,r,c in kept if old.split(day,r,c)=="cal" and old.adapt.inside(r,c)]
            scope_data={"cal":(refs,get(archive/f"scan_{day}.json")["area_km2"])}
        else:
            search,aff,inv=reference_sets(day,data)
            previous,area=search["full_supported"]
            forward=common(day)[-2]
            pts=[]
            for role,p in previous:
                a,b,c=p
                lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
                col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
                pts.append((role,p,row,col))
            full=[(role,p) for role,p,_,_ in old.retained(pts,tiles)]
            scope_data={"full":(full,get(old.BASE/f"grid_{day}.json")["area_km2"]),"sub":search["external_supported"]}
        daily[day]={};refsinfo[day]={}
        for scope,(refs,area) in scope_data.items():
            roles=Counter(k for k,_ in refs);n=roles["ship"]
            totals[scope][0]+=n;totals[scope][1]+=area
            refsinfo[day][scope]={"reference_roles":roles,"area_km2":area,"extra_budget":int(area//1000)}
            daily[day][scope]={}
            with np.load(data/HERE.name/f"{day}_{scope}_scores.npz") as scores:
                for arm in ("base",*ARMS):
                    values=mark(scores[arm],refs,aff,inv)
                    merge[scope][arm].extend(values)
                    if not late:
                        dailymarks[day][arm]=values
                        continue
                    item=summaries(values,n,area,locks[arm]);old.check_rank(values,n,item)
                    daily[day][scope][arm]=item
                    if arm=="base":
                        path=(archive if scope=="full" else geo)/f"scores_{day}.json"
                        oldscope="searchable" if scope=="full" else "external_supported"
                        assert item==get(path)["models"]["position"][oldscope];nh+=1
    pooled={}
    for scope,arms in merge.items():
        n,area=totals[scope];pooled[scope]={"ships":n,"area_km2":area,"models":{}}
        for arm,vals in arms.items():
            vals.sort(key=lambda x:-x[0])
            if not late:locks[arm]=perf(vals,n,area)[0]
            item=summaries(vals,n,area,locks[arm]);old.check_rank(vals,n,item)
            if arm=="base":
                if late:
                    path=(archive if scope=="full" else geo)/"pooled.json"
                    oldscope="searchable" if scope=="full" else "external_supported"
                    assert item==get(path)[oldscope]["models"]["position"]
                else:assert item==get(archive/"calibration.json")["pooled"]["position"]
                nh+=1
            pooled[scope]["models"][arm]=item
    if not late:
        for day,models in dailymarks.items():
            meta=refsinfo[day]["cal"]
            for k,vals in models.items():
                daily[day]["cal"][k]=summaries(vals,meta["reference_roles"]["ship"],meta["area_km2"],locks[k])
        out("thresholds.json",dict(locks=locks,ref=refsinfo,pooled=pooled,daily=daily,archive_equal=nh))
        return
    def r80(row):return row["ranking"]["first_group_at_recall80"]
    control=("coverage","null271","null619")
    stages={}
    for scope in ("full","sub"):
        models=pooled[scope]["models"]
        stages[scope+"_fewer_total_extra"]={k:r80(models["context"])["fp"]<r80(models[k])["fp"] for k in control}
    for day in LATE:
        models=daily[day]["full"]
        stages[day+"_nonship_not_increased"]={k:r80(models["context"])["breakdown"].get("explicit_nonship",0)
                                                <=r80(models[k])["breakdown"].get("explicit_nonship",0) for k in control}
    out("results.json",dict(reference=refsinfo,pooled=pooled,daily=daily,registered_gate=all(all(v.values()) for v in stages.values()),
        gate_components=stages,archive_equal=nh,threshold_sha256=hashlib.sha256((HERE/"thresholds.json").read_bytes()).hexdigest()))
    print("Verified original rankings, counts, subdomain scoring and denominators.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["cal","late"]);p.add_argument("data",type=Path);p.add_argument("project",type=Path)
    a=p.parse_args();main(a.data,a.project,a.stage)
