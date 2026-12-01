"""Independent original ground matcher, whole-area partition, and fixed-threshold decomposition."""
from collections import Counter,defaultdict
import numpy as np
from shapely.geometry import box
from run import HERE,ROOT,DATA,EARLY,LATE,SOURCE,REGIONS,NAMES,load,read,put,mark,fuse,point,Coast,scan,split,adapt
from affine import Affine
from assess import mark as official_mark
from shorelines import inside

def areas(day,cases):
    primary=next(iter(cases.values()));aff=primary["aff"]
    folder=DATA/"dense_polar_channels"/day
    files=read(folder/"grid.json")["files"]
    xy=[]
    for name in files:
        r,c=map(int,name[:-4].split("_"));xy.extend([aff*(c,r),aff*(c+512,r+512)])
    inv=primary["inv"];forward=scan.geolibs()[1].from_crs(4326,inv.source_crs,always_xy=True)
    coast=Coast(np.atleast_2d(xy),forward,inv);land=coast.land
    buffers={rad:land.buffer(rad,quad_segs=64) for rad in (1980,2000,2020)}
    cells={s:np.zeros(3,dtype="int64") for s in cases}
    external=None if day in EARLY else np.load(DATA/"multidate_dense_control"/(day+"_domain.npz"))
    for name in files:
        r0,c0=map(int,name[:-4].split("_"))
        if day in EARLY and split(day,r0,c0)!="cal":continue
        with np.load(folder/name) as z:
            r,c,h,w=z["core"];valid=z["domain"][r:r+h,c:c+w].copy()
        if day in EARLY:
            rr,cc=np.ogrid[r0:r0+h,c0:c0+w];valid&=adapt.inside(rr,cc)
        if not valid.any():continue
        grid=aff*Affine.translation(c0,r0)
        bounds=box(*(grid*(0,h)),*(grid*(w,0)))
        on_land=inside(land,valid.shape,grid,bounds)
        near=inside(buffers[2000],valid.shape,grid,bounds)
        band=np.where(on_land,2,near.astype("i1"))
        edge=inside(buffers[2020],valid.shape,grid,bounds)&~inside(buffers[1980],valid.shape,grid,bounds)&valid
        rr,cc=np.where(edge)
        if len(rr):band[rr,cc]=coast(np.column_stack(grid*(cc+.5,rr+.5)))
        for scope in cases:
            use=(valid&external[name[:-4]]) if scope.startswith("external") else valid
            cells[scope]+=np.bincount(band[use],minlength=3)
    if external is not None:external.close()
    records={}
    for key,v in cells.items():
        assert abs(v.sum()*.0004-cases[key]["area"])<1e-8
        records[key]=dict(cells={k:int(v[i]) for i,k in enumerate(REGIONS)},
                          area_km2={k:float(v[i]*.0004) for i,k in enumerate(REGIONS)})
    if day in LATE:
        old=read(HERE.parent/"coastal_scope_density"/("summary_"+day+".json"))["area"]["maps"]["natural_earth"]["cells"]
        assert all(old.get(name,0)==int(cells["full_supported"][i]) for i,name in enumerate(REGIONS))
    return records

def main():
    locks=read(HERE/"locks.json")["settings"];output={};panels=defaultdict(dict);pool=defaultdict(list);totals=defaultdict(list);checks=0
    for day in (*EARLY,*LATE):
        cases=load(day);output[day]=areas(day,cases)
        for scope,c in cases.items():
            n=int((c["refrole"]=="ship").sum());extent=c["area"]
            for arm in ("uniform","random","coast"):
                delta=locks[arm]["strict"]["delta"];t=mark(c,arm,delta)
                score=c["score"]+delta*c["flags"][arm];order=np.argsort(-score,kind="stable")
                calls=np.column_stack([score[order],c["raw"][order,1:]])
                m=official_mark(calls,c["refs"],c["aff"],c["inv"])
                assert np.array_equal([x for x,_ in m],t[0]) and np.array_equal([v for _,v in m],np.asarray(NAMES)[t[1]])
                checks+=1
                if day in LATE and arm in ("uniform","coast"):
                    for threshold_src in ("uniform","coast"):
                        cut=locks[threshold_src]["strict"]["threshold"]
                        tag=arm+"_ranking__"+threshold_src+"_threshold"
                        panels[day].setdefault(scope,{})[tag]=point(*t[:2],n,extent,cut)
                        pool[scope,tag].append(t)
            if day in LATE:totals[scope].append((n,extent))
    for (s,tag),tables in pool.items():
        n,a=np.sum(totals[s],axis=0);source=tag.split("__")[1].split("_")[0]
        panels["pooled"].setdefault(s,{})[tag]=point(*fuse(tables),int(n),float(a),locks[source]["strict"]["threshold"])
    put("verification.json",dict(independent_previous_matcher_complete_score_lists=checks,
        original_late_whole_area_by_distance_reproduced=2,original_area_reconciled_by_date_and_scope=output,
        strict_fixed_threshold_and_score_separation=panels))

if __name__=="__main__":main()
