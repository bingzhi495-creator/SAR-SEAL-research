"""Prepare complete 20 m sea cells, then run and score the frozen source detectors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CHUNK=512
HALO=26

def geolibs():
    sys.path.insert(0,str(ROOT/"denmark_sar_teacher/private/geodeps"))
    sys.path.insert(0,str(ROOT))
    from affine import Affine
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from shapely.geometry import box,shape
    from shapely.ops import transform
    from shapely.prepared import prep
    return Affine,Transformer,geometry_mask,box,shape,transform,prep

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def geometry(day):
    Affine,Transformer,_,_,shape,transform,_=geolibs()
    if day=="20200719":
        stage=ROOT/"combined_rd_models/private"/day
        cover=ROOT/"third_development_footprint/additional"/day/"private"
    elif day=="20200724":
        stage=ROOT/"teacher_direct_rd/private"/day
        cover=ROOT/"later_acquisitions"/day/"private"
    else:
        raise ValueError("Unregistered date")
    official=ROOT/"teacher_cohort_overlap/private"/day/"official"
    feature,=read(cover/"water_ne.geojson")["features"]
    water=shape(feature["geometry"])
    meta=read(official/"image.json")
    grid=Affine(*meta["affine"])
    assert (grid.a,grid.b,grid.d,grid.e)==(10,0,0,-10)
    forward=Transformer.from_crs(4326,meta["epsg"],always_xy=True)
    inverse=Transformer.from_crs(meta["epsg"],4326,always_xy=True)
    sea=transform(forward.transform,water)
    return stage,cover,official,water,feature["properties"],grid,sea,forward,inverse

def prepare(day,folder):
    Affine,_,geometry_mask,box,_,_,prep=geolibs()
    from dense import normalize
    stage,_,official,_,props,grid,sea,_,_=geometry(day)
    arrays=[np.load(p,allow_pickle=False,mmap_mode="r") for p in
            (stage/"raw/VH_dB.npy",official/"VH_dB.npy",stage/"support.npy",official/"VH_physical.npy")]
    h,w=arrays[0].shape
    assert all(a.shape==(h,w) for a in arrays)
    base=grid*Affine.scale(2)
    west,south,east,north=sea.bounds
    left,top=(~base)*(west,north)
    right,bottom=(~base)*(east,south)
    interior=prep(sea)
    cells=tiles=0
    chunk_ids=[]
    for r in range(max(0,int(top)//CHUNK)*CHUNK,min(h//2,int(np.ceil(bottom))),CHUNK):
        for c in range(max(0,int(left)//CHUNK)*CHUNK,min(w//2,int(np.ceil(right))),CHUNK):
            rend=min(r+CHUNK,h//2)
            cend=min(c+CHUNK,w//2)
            bounds=box(*(base*(c,rend)),*(base*(cend,r)))
            if not interior.intersects(bounds):
                continue
            r0,c0=max(0,r-HALO),max(0,c-HALO)
            r1,c1=min(h//2,rend+HALO),min(w//2,cend+HALO)
            h2,w2=r1-r0,c1-c0
            sl=np.s_[2*r0:2*r1,2*c0:2*c1]
            raw,focus,support,phys=(a[sl] for a in arrays)
            observed=(support!=0)&(phys!=0)&(raw!=-32768)&(focus!=-32768)
            if not observed.any():
                continue
            footprint=box(*(base*(c0,r1)),*(base*(c1,r0)))
            if not interior.covers(footprint):
                polygon=sea.intersection(footprint)
                if polygon.area==0:
                    continue
                observed &= geometry_mask([polygon],observed.shape,grid*Affine.translation(c0*2,r0*2),invert=True)
            valid=observed.reshape(h2,2,w2,2).all((1,3))
            if not valid.any():
                continue
            fields={}
            for k,arr in (("rd",raw),("focused",focus)):
                power=np.power(10.,np.where(observed,arr,0).astype("f8")/10.)
                db=10*np.log10(np.maximum(power.reshape(h2,2,w2,2).mean((1,3)),1e-20))
                fields[k],domain=normalize(db,valid)
            sr,sc=r-r0,c-c0
            core=domain[sr:sr+rend-r,sc:sc+cend-c]
            if not core.any():
                continue
            name=f"{r}_{c}.npz"
            np.savez(folder/name,**fields,domain=domain,offset=[r0,c0],core=[sr,sc,rend-r,cend-c])
            cells+=int(core.sum())
            tiles+=1
            chunk_ids.append(name)
    area=cells*.0004
    assert 0<area<props["area_km2"]*1.005
    dump(folder/"grid.json",dict(files=chunk_ids,tiles=tiles,cells=cells,cell_area_km2=.0004,
                                original_km2=props["area_km2"],area_km2=area))
    print(day,tiles,cells,area,flush=True)

def predict(folder,cache):
    import torch
    from dense import infer,load_models,peak_indices,RANKERS,suppress
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets=load_models(cache,device)
    roster=read(folder/"grid.json")["files"]
    possible={k+"_"+m:[] for k in ("rd","focused") for m in RANKERS}
    for name in roster:
        with np.load(folder/name,allow_pickle=False) as z:
            r0,c0=z["offset"]
            sr,sc,height,width=z["core"]
            domain=z["domain"]
            for k in ("rd","focused"):
                for model,field in infer(z[k],nets,device).items():
                    rr,cc=peak_indices(field,domain)
                    keep=(rr>=sr)&(cc>=sc)&(rr<sr+height)&(cc<sc+width)
                    rr,cc=rr[keep],cc[keep]
                    possible[k+"_"+model].extend(("sea",float(s),0,0,int(r),int(c),float(c)*20.,float(r)*20.)
                            for s,r,c in zip(field[rr,cc],r0+rr,c0+cc))
    out={k:np.asarray([(p[1],p[4],p[5]) for p in suppress(v)],dtype="f8") for k,v in possible.items()}
    np.savez_compressed(folder/"calls.npz",**out)
    print({k:len(v) for k,v in out.items()},flush=True)

def referenced(day,folder):
    Affine,_,_,_,_,_,prep=geolibs()
    from score_ground import reference_by_product
    _,cover,_,water,props,grid,_,forward,inverse=geometry(day)
    roster=set(read(folder/"grid.json")["files"])
    prod=props["product"]
    events=reference_by_product(cover/"source.csv",{prod:prep(water)})[prod]
    base=grid*Affine.scale(2)
    keep=[]
    for role,pt in events:
        lon=np.degrees(np.arctan2(pt[1],pt[0]))
        lat=np.degrees(np.arctan2(pt[2],np.hypot(pt[0],pt[1])))
        c,r=np.floor((~base)*forward.transform(lon,lat)).astype(int)
        name=f"{r//CHUNK*CHUNK}_{c//CHUNK*CHUNK}.npz"
        if name in roster:
            with np.load(folder/name) as z:
                r0,c0=z["offset"]
                if z["domain"][r-r0,c-c0]:
                    keep.append((role,pt))
    return events,keep,base,inverse

def score(day,folder):
    from score_ground import mark_scene,metrics,curve
    events,keep,base,inverse=referenced(day,folder)
    info=read(folder/"grid.json")
    info.pop("files")
    counts=Counter(k for k,_ in keep)
    full=Counter(k for k,_ in events)
    n,area=counts["ship"],info["area_km2"]
    source=read(HERE/"source.json")["source_held"]
    calibration=(day=="20200719")
    locked={} if calibration else read(HERE/"thresholds.json")
    results={}
    with np.load(folder/"calls.npz") as all_calls:
        for k in all_calls:
            s,r,c=all_calls[k].T
            lon,lat=np.deg2rad(inverse.transform(*(base*(c+.5,r+.5))))
            pos=6371008.8*np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]
            calls=[(float(v),xyz,"mosaic") for v,xyz in zip(s,pos)]
            marks,merges=mark_scene(keep,calls)
            assert not merges
            if calibration:
                points=curve(marks,n,area)
                strict=max((p for p in points if p["tp"] and p["precision"]>=.9 and p["fp_per_1000_km2"]<=1),
                           key=lambda p:(p["tp"],p["threshold"]),default=None)
                loose=next((p for p in points if p["recall"]>=.8),None)
                locked[k]=dict(source_f1=source[k.split("_",1)[1]]["threshold"],
                               strict=strict["threshold"] if strict else None,recall80=loose["threshold"] if loose else None)
            outcomes={}
            for op,t in locked[k].items():
                if t is None:
                    outcomes[op]=None
                    continue
                tally=Counter(role for v,role in marks if v>=t)
                result=metrics(tally,n,area,t)
                fullmarks,_=mark_scene(events,[row for row in calls if row[0]>=t])
                result["all_reference_area"]=metrics(Counter(m for _,m in fullmarks),full["ship"],info["original_km2"],t)
                outcomes[op]=result
            results[k]=dict(candidates=len(calls),outcomes=outcomes)
    if calibration:
        dump(HERE/"thresholds.json",locked)
    dump(HERE/(day+".json"),dict(date=day,grid=info,inside_references=dict(counts),all_references=dict(full),results=results))
    print(day,n,area,{k:{op:(s["tp"],s["fp"]) if s else None for op,s in v["outcomes"].items()} for k,v in results.items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","predict","score"))
    p.add_argument("day",choices=("20200719","20200724"))
    p.add_argument("data",type=Path)
    args=p.parse_args()
    cache=args.data/"ossdd_dense_detector"
    folder=cache/args.day
    folder.mkdir(exist_ok=True,parents=True)
    if args.stage=="prepare":
        prepare(args.day,folder)
    elif args.stage=="predict":
        predict(folder,cache)
    else:
        geolibs()
        score(args.day,folder)

