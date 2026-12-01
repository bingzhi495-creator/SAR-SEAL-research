"""Apply fixed earlier-image extraction to two additional pre-registered historical development scenes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
from pathlib import Path
from types import SimpleNamespace
import argparse
import os
import sys

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.ops import transform
from shapely.prepared import prep

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
HARD=PROJECT/"archive_background"
sys.path.insert(0,str(HARD))
from source import acquire,reply,record,write_atomic,URL,read,save
from raster import VH,Transformer
from register import land_check
from analyze import coordinates,signature
from score_ground import geocode,reference_by_product

DAYS=("20200719","20200724","20200824","20200910")
NEW=DAYS[2:]
CACHE=Path(os.environ.get("SAR_HISTORY_EXPERIMENT_DIRECTORY","D:/SAR_ARCHIVE_BACKGROUND_20261201/soft"))


def evidence(day,with_truth):
    if day not in DAYS:raise ValueError("Unregistered development date")
    fp=(PROJECT/"third_development_footprint/additional"/day/"private" if day==DAYS[0] else PROJECT/"later_acquisitions"/day/"private")
    signals=(PROJECT/"third_development_signal/additional"/day/"private" if day==DAYS[0] else fp)
    src,=read(fp/"water_ne.geojson")["features"]
    scene=src["properties"]["product"]
    water=shape(src["geometry"])
    reg={scene:prep(water)}
    area=src["properties"]["area_km2"]
    pieces={str(z["properties"]["id"]):prep(shape(z["geometry"])) for z in read(fp/"searchable.geojson")["features"]}
    fname=PROJECT/"rolling_proposals/expanded"/day/"private/zero100.json" if day==DAYS[0] else fp/"base_zero100.json"
    a=SimpleNamespace(validation=signals/"native",safe=PROJECT/"engineering_local/safe_annotations",predictions=fname,format="projected")
    points=geocode(a,reg,pieces,len(pieces)).get(scene,[])
    truth=reference_by_product(fp/"source.csv",reg)[scene] if with_truth else None
    return water,scene,area,len(pieces),points,truth


def inventory(day):
    CACHE.mkdir(parents=True,exist_ok=True)
    water,slc,_,_,_,_=evidence(day,False)
    parts=slc.split("_")
    start=datetime.strptime(parts[5],"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    end=datetime.strptime(parts[6],"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    orb=int(parts[7])
    iso=lambda t:t.strftime("%Y-%m-%dT%H:%M:%SZ")
    results=reply(URL+"/search",params=dict(collections="sentinel-1-grd",bbox=",".join(map(str,water.bounds)),limit=100,
                    datetime=iso(start-timedelta(minutes=3))+"/"+iso(end+timedelta(minutes=3)))).json()
    assert results["numberMatched"]==len(results["features"])
    accepted=[]
    for f in results["features"]:
        p=f["properties"]
        if not (f["id"].startswith(parts[0]+"_IW_GRDH_1SDV_") and p["sat:absolute_orbit"]==orb and "vh" in f["assets"]):continue
        t0=datetime.fromisoformat(p["start_datetime"].replace("Z","+00:00"))
        t1=datetime.fromisoformat(p["end_datetime"].replace("Z","+00:00"))
        overlap=max(0.,(min(end,t1)-max(start,t0)).total_seconds())
        if overlap:accepted.append((overlap,water.intersection(shape(f["geometry"])).area,f["id"],f))
    if not accepted:raise ValueError("No current GRD overlaps source SLC in time")
    selected=max(accepted,key=lambda z:z[:3])[-1]
    inv=acquire(day,sea=water,current=selected,cache=CACHE)
    current=inv["current"]
    folder=CACHE/current["product"]
    folder.mkdir(exist_ok=True)
    if not (folder/"vh.xml").exists():write_atomic(folder/"vh.xml",reply(current["annotation"]).content)
    centre=water.centroid
    inv["epsg"]=(32600 if centre.y>=0 else 32700)+int(np.floor((centre.x+180)/6))+1
    save(CACHE/("inventory_"+day+".json"),inv)
    public=dict(day=day,platform=current["platform"],relative_orbit=current["relative_orbit"],current_control_product=current["product"],
                epsg=inv["epsg"],cycles=[dict(days_before=g["nominal_days_before"],nominal_polygon_union_fraction=g["polygon_union_fraction"],
                        products=[dict(id=p["product"],measurement=p["vh"],annotation=p["annotation"]) for p in g["parts"]]) for g in inv["cycles"]])
    save(HERE/("inventory_"+day+".json"),public)


def scenes(day):
    inv=read(CACHE/("inventory_"+day+".json"))
    epsg=inv["epsg"]
    return inv,epsg,[[VH(p,epsg,cache=CACHE) for p in g["parts"]] for g in inv["cycles"]]


def groundcheck(day):
    inv,epsg,hist=scenes(day)
    raw=VH(inv["current"],epsg,cache=CACHE)
    checked=land_check(raw,hist,epsg,shape(inv["current"]["outline"]))
    ok=all(v["median_within_patch_rank_correlation"]>v["median_180degree_rank_correlation"] for v in checked.values())
    save(HERE/("geocheck_"+day+".json"),dict(land_confirmation=bool(ok),passes=checked))


def prefetch(day):
    _,epsg,hist=scenes(day)
    water,_,_,_,points,_=evidence(day,False)
    tf=Transformer.from_crs(4326,epsg,always_xy=True)
    e,n=coordinates([p for _,p,_ in points],tf)
    sea=transform(tf.transform,water)
    x0,y0,x1,y1=sea.bounds
    x,y=np.meshgrid(np.arange(np.ceil(x0/1000),np.ceil(x1/1000))*1000,np.arange(np.ceil(y0/1000),np.ceil(y1/1000))*1000)
    inside=shapely.contains_xy(sea,x,y)
    e,n=np.r_[e,x[inside]],np.r_[n,y[inside]]
    offsets=np.array([(i,j) for i in (-500,0,500) for j in (-500,0,500)])
    for group in hist:
        for product in group:
            y,x,ok=product.native_locations(e,n,offsets)
            ids=np.unique((y[ok]//product.th)*product.cols+x[ok]//product.tw)
            with ThreadPoolExecutor(10) as pool:list(pool.map(product.obtain,map(int,ids)))


def measure(day):
    inv,epsg,hist=scenes(day)
    ground=read(HERE/("geocheck_"+day+".json"))["land_confirmation"]
    water,_,_,_,points,truth=evidence(day,True)
    t=Transformer.from_crs(4326,epsg,always_xy=True)
    rx,ry=coordinates([p for _,p in truth],t)
    cx,cy=coordinates([p for _,p,_ in points],t)
    sea=transform(t.transform,water)
    x0,y0,x1,y1=sea.bounds
    xx,yy=np.meshgrid(np.arange(np.ceil(x0/1000),np.ceil(x1/1000))*1000,np.arange(np.ceil(y0/1000),np.ceil(y1/1000))*1000)
    good=shapely.contains_xy(sea,xx,yy)
    east=np.r_[rx,cx,xx[good]]
    north=np.r_[ry,cy,yy[good]]
    contrast=signature(hist,east,north) if ground else np.full(east.shape,np.nan)
    np.savez(CACHE/("measured_"+day+".npz"),east=east,north=north,contrast=contrast)
    ref,calls,grid=np.split(contrast,[len(rx),len(rx)+len(cx)])
    save(HERE/("coverage_"+day+".json"),dict(registered_references=len(rx),supported_references=int(np.isfinite(ref).sum()),
            archive_supported_calls=int(np.isfinite(calls).sum()),all_water_calls=len(calls),
            sea_lattice_1000m=int(len(grid)),sea_lattice_supported=int(np.isfinite(grid).sum()),fallback_entire_pass=not ground))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("inventory","register","prefetch","measure"))
    p.add_argument("day",choices=NEW)
    args=p.parse_args()
    {"inventory":inventory,"register":groundcheck,"prefetch":prefetch,"measure":measure}[args.stage](args.day)
