"""Cross-tabulate the locked event labels against two independently produced land-cover maps."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from sites import BASE, DAYS, sites
from acquire_positive import PublicSession

LOCAL=Path(__file__).resolve().parent
sys.path.insert(0,str(LOCAL/"private/runtime"))
import rasterio
from rasterio.windows import Window

PROBA="https://zenodo.org/records/3939050/files/PROBAV_LC100_global_v3.0.1_2019-nrt_Discrete-Classification-map_EPSG-4326.tif"
WORLD="https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/"


def tile_name(lon,lat):
    x,y=(int(np.floor(v/3)*3) for v in (lon,lat))
    name=f"{'N' if y>=0 else 'S'}{abs(y):02d}{'E' if x>=0 else 'W'}{abs(x):03d}"
    return f"ESA_WorldCover_10m_2020_v100_{name}_Map.tif"


def get_world(name):
    dest=LOCAL/"private"/name
    if dest.is_file():
        return dest
    with PublicSession() as session, session.get(WORLD+name+"?request=fullaudit",stream=True,timeout=90) as r:
        if r.status_code==404:
            return None
        r.raise_for_status()
        if r.status_code!=200 or "Content-Range" in r.headers:
            raise ValueError("Incomplete map tile")
        tmp=dest.with_suffix(".partial")
        with tmp.open("wb") as out:
            for chunk in r.iter_content(1<<20):
                out.write(chunk)
        if r.headers.get("Content-Length") and tmp.stat().st_size!=int(r.headers["Content-Length"]):
            raise ValueError("Map tile size mismatch")
        with rasterio.open(tmp) as src:
            if src.count!=1 or src.crs.to_epsg()!=4326 or src.width!=36000 or src.height!=36000:
                raise ValueError("Unexpected WorldCover tile")
        tmp.replace(dest)
    return dest


def pixels(src, coords):
    xx,yy=coords.T
    trans=src.transform
    if src.crs.to_epsg()!=4326 or trans.b!=0 or trans.d!=0 or trans.a<=0 or trans.e>=0:
        raise ValueError("Expected north-up WGS84 map")
    col=np.floor((xx-trans.c)/trans.a).astype(int)
    row=np.floor((yy-trans.f)/trans.e).astype(int)
    if min(col)<0 or min(row)<0 or max(col)>=src.width or max(row)>=src.height:
        raise ValueError("Coordinates outside authoritative map extent")
    return row,col


def sample_world(src,coords):
    row,col=pixels(src,coords)
    h,w=src.block_shapes[0]
    group=(row//h)*((src.width+w-1)//w)+col//w
    result=np.empty(len(coords),np.uint8)
    order=np.argsort(group)
    groups=np.split(order,np.flatnonzero(np.diff(group[order]))+1)
    for ids in groups:
        y,x=row[ids[0]]//h*h,col[ids[0]]//w*w
        data=src.read(1,window=Window(x,y,min(w,src.width-x),min(h,src.height-y)))
        result[ids]=data[row[ids]-y,col[ids]-x]
    return result


def category(code,product):
    if code in (0,255):
        return "unknown"
    if product=="proba":
        if code in (80,200): return "water"
        if code in (70,90): return "snow_or_wetland"
        if code in (20,30,40,50,60,100) or 111<=code<=116 or 121<=code<=126: return "mapped_land"
    else:
        if code==80: return "water"
        if code in (70,90,95): return "snow_or_wetland"
        if code in (10,20,30,40,50,60,100): return "mapped_land"
    raise ValueError(f"Unrecognized {product} class {code}")


def sample_proba(coords):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_CONNECTTIMEOUT="10",
                      GDAL_HTTP_TIMEOUT="60",GDAL_HTTP_MAX_RETRY="2"):
        with rasterio.open("/vsicurl/"+PROBA) as data:
            y,x=pixels(data,coords)
            window=Window(x.min(),y.min(),np.ptp(x)+1,np.ptp(y)+1)
            crop=data.read(1,window=window)
            return crop[y-y.min(),x-x.min()]


def run():
    (LOCAL/"private").mkdir(exist_ok=True)
    pts={d:sites(BASE,d) for d in DAYS}
    print("Prepared four fixed rosters",flush=True)
    names=sorted({tile_name(x,y) for rows in pts.values() for x,y,_ in rows})
    with ThreadPoolExecutor(4) as pool:
        tiles=dict(zip(names,pool.map(get_world,names)))
    print("WorldCover tiles or catalog gaps",len(tiles),flush=True)
    out={}
    summaries={}
    for d,rows in pts.items():
        coords=np.asarray([(x,y) for x,y,_ in rows])
        proba=sample_proba(coords)
        world=np.zeros(len(coords),dtype=np.uint8)
        by_tile=defaultdict(list)
        for i,(x,y) in enumerate(coords):
            by_tile[tile_name(x,y)].append(i)
        for name,ids in by_tile.items():
            if tiles[name] is not None:
                with rasterio.open(tiles[name]) as data:
                    world[ids]=sample_world(data,coords[ids])
        agg=defaultdict(Counter)
        for (_,_,label),v,w in zip(rows,proba,world):
            a,b=category(int(v),"proba"),category(int(w),"world")
            agg[label][a+" / "+b]+=1
        out[d]={k:dict(v) for k,v in agg.items()}
        summaries[d]={"cells":agg["area_grid"].total(),"area_grid_km2":.04*agg["area_grid"].total(),
                      "detailed_tiles":{n:bool(tiles[n]) for n in by_tile}}
        print("Measured",d,summaries[d]["cells"],flush=True)
    pooled=defaultdict(Counter)
    for groups in out.values():
        for label,counts in groups.items():
            pooled[label].update(counts)
    result=dict(split="additional development only",scope="original Natural Earth exposure; unchanged fixed dual scores",
                units="2019 PROBA-V 100 m category / 2020 WorldCover 10 m category",
                grid_step_m=200,summary=summaries,pooled={k:dict(v) for k,v in pooled.items()},by_date=out)
    (LOCAL/"aggregate.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
