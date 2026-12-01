"""Count all reports against the published historical reference on registered sea areas."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from grid import HERE,ROOT,DATES,scan,common
sys.path.insert(0,str(ROOT/"ossdd_dense_adaptation"))
from evaluate import perf,xyz

def get_refs(day,cache):
    Affine,_,_,_,_,_,prep=scan.geolibs()
    from score_ground import reference_by_product
    folder,feature,water,_,grid,_,forward,inverse=common(day)
    prod=feature["properties"]["product"]
    original=reference_by_product(folder/"source.csv",{prod:prep(water)})[prod]
    manifest=scan.read(cache/"grid.json")
    names=set(manifest["files"])
    base=grid*Affine.scale(2)
    points=[]
    for role,pos in original:
        lat=np.rad2deg(np.arctan2(pos[2],np.hypot(pos[0],pos[1])))
        lon=np.rad2deg(np.arctan2(pos[1],pos[0]))
        c,r=np.floor((~base)*forward.transform(lon,lat)).astype(int)
        name=f"{r//scan.CHUNK*scan.CHUNK}_{c//scan.CHUNK*scan.CHUNK}.npz"
        if name in names:
            with np.load(cache/name,allow_pickle=False) as z:
                r0,c0=z["offset"]
                if z["domain"][r-r0,c-c0]:
                    points.append((role,pos))
    return original,points,base,inverse,manifest

def summarize(marks,ships,area,locks):
    from score_ground import metrics
    _,at,diag=perf(marks,ships,area)
    score=np.asarray([s for s,_ in marks])
    roles=np.asarray([role for _,role in marks])
    ends=np.flatnonzero(np.r_[score[:-1]!=score[1:],True])
    true=np.cumsum(roles=="tp")[ends]
    extra=np.cumsum((roles!="tp")&(roles!="ignored"))[ends]
    high=np.flatnonzero(true>=.8*ships)
    oracle=None
    if len(high):
        i=ends[high[0]]
        oracle=metrics(Counter(roles[:i+1].tolist()),ships,area,float(score[i]))
    diag.update(max_tp_at_area_budget=int(true[extra<=int(area/1000)].max(initial=0)),
                first_group_at_recall80=oracle)
    return dict(locked={n:at(t) for n,t in locks.items()},ranking=diag)

def main(data,hard=False):
    from score_ground import mark_scene,metrics
    root=data/HERE.name
    if hard:
        locks={k+"__rd":v for k,v in scan.read(ROOT/"dense_hard_background/thresholds.json").items()}
    else:
        all_locks=scan.read(ROOT/"ossdd_dense_adaptation/thresholds.json")
        locks={k:v for k,v in all_locks.items() if k.split("__")[0] in {"position_rd","random_rd","source"}}
    suffix="_hard" if hard else ""
    assert len(locks)==6
    assert all((root/d/("calls"+suffix+".npz")).is_file() for d in DATES)
    scan.dump(HERE/("july_thresholds"+suffix+".json"),locks)
    pooled={}
    covered_n=0
    total_area=0
    for day in DATES:
        cache=root/day
        original,admitted,base,inverse,manifest=get_refs(day,cache)
        full=Counter(k for k,_ in original)
        covered=Counter(k for k,_ in admitted)
        n=covered["ship"]
        area=manifest["area_km2"]
        covered_n+=n
        total_area+=area
        results={}
        with np.load(cache/("calls"+suffix+".npz"),allow_pickle=False) as src:
            assert set(src)==set(locks)
            for k in src.files:
                calls=xyz(src[k],inverse,base)
                marks,merges=mark_scene(admitted,calls)
                other,merges_full=mark_scene(original,calls)
                assert not merges and not merges_full
                results[k]=dict(searchable=summarize(marks,n,area,locks[k]),
                                original=summarize(other,full["ship"],area,locks[k]))
                pooled.setdefault(k,[]).extend(marks)
        scan.dump(HERE/(day+"_scores"+suffix+".json"),dict(date=day,searchable=dict(area_km2=area,roles=dict(covered)),
                  original=dict(area_km2=manifest["original_area_km2"],roles=dict(full),
                                false_report_exposure_km2=area),models=results))
        print(day,covered,area,flush=True)
    results={k:summarize(sorted(v,key=lambda p:-p[0]),covered_n,total_area,locks[k]) for k,v in pooled.items()}
    scan.dump(HERE/("pooled"+suffix+".json"),dict(searchable_area_km2=total_area,searchable_ships=covered_n,
              integer_false_report_budget=int(total_area/1000),models=results,formal_confirmation="unscored"))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("--hard",action="store_true")
    scan.geolibs()
    args=p.parse_args()
    main(args.data,args.hard)

