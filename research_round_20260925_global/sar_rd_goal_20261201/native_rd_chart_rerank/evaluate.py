"""Lock only on July's saved spatial calibration partition and replay historical whole-sea evaluation."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import hashlib
import os
import sys
import numpy as np
from chart_scores import HERE,DAYS,write
from associate import ARMS


def main(project,data,cache,stage):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as previous
    from run import get
    previous.prior.scan.geolibs()
    from assess import reference_sets,mark,summaries,perf
    from grid import common
    late=stage=="late"
    lockfile=HERE/"thresholds.json"
    locks=get(lockfile)["locks"] if late else {}
    pooled_marks=defaultdict(lambda:defaultdict(list))
    marks_date={}
    meta={};total=defaultdict(lambda:[0,0.]);checks=0
    for day in (DAYS[2:] if late else DAYS[:2]):
        tiles=data/"dense_polar_channels"/day
        if not late:
            _,entries,aff,inv=previous.adapt.read_truth(day,data)
            retained=previous.retained(entries,tiles)
            refs=[(role,p) for role,p,r,c in retained if previous.split(day,r,c)=="cal" and previous.adapt.inside(r,c)]
            scope_data={"cal":(refs,get(previous.HERE/f"scan_{day}.json")["area_km2"])}
        else:
            search,aff,inv=reference_sets(day,data)
            accepted,_=search["full_supported"]
            forward=common(day)[-2]
            positions=[]
            for role,p in accepted:
                x,y,z=p
                lon,lat=np.rad2deg([np.arctan2(y,x),np.arctan2(z,np.hypot(x,y))])
                col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
                positions.append((role,p,row,col))
            full=[(role,p) for role,p,_,_ in previous.retained(positions,tiles)]
            scope_data={"full":(full,get(previous.BASE/f"grid_{day}.json")["area_km2"]),
                        "sub":search["external_supported"]}
        for scope,(refs,area) in scope_data.items():
            roles=Counter(k for k,_ in refs)
            n=roles["ship"]
            meta[f"{day}_{scope}"]=dict(roles=roles,area_km2=area)
            total[scope][0]+=n;total[scope][1]+=area
            with np.load(cache/f"{day}_{scope}_scores.npz",allow_pickle=False) as banks:
                assert set(banks.files)==set(ARMS)
                for arm in ARMS:
                    rows=mark(banks[arm],refs,aff,inv)
                    pooled_marks[scope][arm].extend(rows)
                    marks_date[day,scope,arm]=rows
    pooled={};daily={}
    old_roots={"full":previous.HERE,"sub":HERE.parent/"paired_rd_external_water"}
    scopename={"full":"searchable","sub":"external_supported"}
    for scope,vals in pooled_marks.items():
        n,area=total[scope]
        pooled[scope]=dict(ships=n,area_km2=area,integer_extra_budget=int(area//1000),models={})
        for arm,rows in vals.items():
            rows.sort(key=lambda r:-r[0])
            if not late:locks[arm]=perf(rows,n,area)[0]
            q=summaries(rows,n,area,locks[arm])
            previous.check_rank(rows,n,q)
            pooled[scope]["models"][arm]=q
            if arm=="base":
                if late:ref=get(old_roots[scope]/"pooled.json")[scopename[scope]]["models"]["position"]
                else:ref=get(previous.HERE/"calibration.json")["pooled"]["position"]
                assert q==ref
                checks+=1
    for (day,scope,arm),rows in marks_date.items():
        k=f"{day}_{scope}"
        n=meta[k]["roles"]["ship"];area=meta[k]["area_km2"]
        q=summaries(rows,n,area,locks[arm])
        previous.check_rank(rows,n,q)
        daily.setdefault(k,{})[arm]=q
        if arm=="base" and late:
            ref=get(old_roots[scope]/f"scores_{day}.json")["models"]["position"][scopename[scope]]
            assert q==ref
            checks+=1
    if not late:
        write(lockfile,dict(locks=locks,reference=meta,pooled=pooled,daily=daily,original_score_exact_checks=checks))
    else:
        gate={}
        for scope,item in pooled.items():
            at={a:m["ranking"]["first_group_at_recall80"]["fp"] for a,m in item["models"].items()}
            gate[scope]=at["paired"]<at["base"] and at["paired"]<at["shuffled"]
        write(HERE/"results.json",dict(reference=meta,pooled=pooled,daily=daily,registered_gate=all(gate.values()),
                                     gate_by_scope=gate,calibration_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest(),
                                     original_score_exact_checks=checks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["cal","late"])
    for arg in ["project","data","cache"]:p.add_argument("--"+arg,required=True,type=Path)
    main(**vars(p.parse_args()))
