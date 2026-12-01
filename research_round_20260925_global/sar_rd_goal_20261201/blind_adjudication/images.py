"""Render local real VH/VV focused images for all cases with identical north-up scale and stretch."""
import io
from pathlib import Path
import re
import sys
import tarfile

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import tifffile
import zstandard

from select_cases import ROOT,OUT,ADMIN,DAY,read,save,project
from focused_ceiling.extract import Parts
from pyproj import CRS,Transformer
from shapely.geometry import Point


def fractional(g,lon,lat):
    corner=np.array([g.longitudes,g.latitudes],dtype=np.float64)
    ex=corner[:,1]-corner[:,0]
    ey=corner[:,3]-corner[:,0]
    diag=corner[:,2]-corner[:,1]+corner[:,0]-corner[:,3]
    dx=np.asarray(lon)-corner[0,0]; dy=np.asarray(lat)-corner[1,0]
    det=ex[0]*ey[1]-ey[0]*ex[1]
    u=(ey[1]*dx-ey[0]*dy)/det
    v=(ex[0]*dy-ex[1]*dx)/det
    for _ in range(4):
        rx=ex[0]*u+ey[0]*v+diag[0]*u*v-dx
        ry=ex[1]*u+ey[1]*v+diag[1]*u*v-dy
        ax=ex+diag*np.asarray(v)[...,None]
        ay=ey+diag*np.asarray(u)[...,None]
        d=ax[...,0]*ay[...,1]-ay[...,0]*ax[...,1]
        u=u-(ay[...,1]*rx-ay[...,0]*ry)/d
        v=v-(ax[...,0]*ry-ax[...,1]*rx)/d
    return 511*v,511*u


def choose_chart(case,pieces,geos):
    x,y=case["lonlat"]
    p=Point(x,y)
    choices=[]
    for k,g in geos.items():
        if pieces[k].covers(p):
            row,col=fractional(g,x,y)
            margin=min(row,col,511-row,511-col)
            if margin>=-.001:
                choices.append((margin,-int(k),k,float(row),float(col)))
    if not choices:
        raise ValueError("No source chart covers an admitted item")
    _,_,k,row,col=max(choices)
    return k,row,col


def polarized_images(ids,selected):
    # Save only selected-site VV amplitudes. Collect image-wide display quantiles over the full cohort.
    vvroot=ADMIN/"vv"
    vvroot.mkdir(exist_ok=True)
    stream=Parts(sorted((ROOT/"slc_local/range_cache/train/patches").glob("*.bin")))
    sample={"vv":[],"vh":[]}
    seen=set()
    with zstandard.ZstdDecompressor().stream_reader(stream,closefd=False) as handle:
        with tarfile.open(fileobj=handle,mode="r|") as tar:
            for m in tar:
                match=re.fullmatch(r"DB_OPENSAR_VD_(\d+)_SLC_VV\.tiff?",Path(m.name).name,re.I)
                if not match or match[1] not in ids:
                    continue
                k=match[1]
                assert k not in seen and m.isfile() and m.size<4_000_000
                z=tifffile.imread(io.BytesIO(tar.extractfile(m).read()))
                assert z.shape==(512,512) and np.iscomplexobj(z) and np.isfinite(z).all()
                amp=np.abs(z).astype("float32")
                if k in selected:
                    np.save(vvroot/(k+".npy"),amp,allow_pickle=False)
                sample["vv"].append(amp[4::8,4::8].flatten())
                seen.add(k)
        while handle.read(1024*1024):
            pass
    assert seen==ids and stream.sha.hexdigest()=="f0b7e9d5bdde8078b94446240bdd2bff699d0f697d794f1fbe50f72b0fab9245"
    vhroot=ROOT/"focused_ceiling/private"/DAY/"slc"
    for k in sorted(ids,key=int):
        sample["vh"].append(np.load(vhroot/(k+".npy"),mmap_mode="r",allow_pickle=False)[4::8,4::8].flatten())
    scales={}
    for pol,arrays in sample.items():
        data=np.concatenate(arrays)
        scales[pol]=np.quantile(20*np.log10(data[data>0].astype("float64")),[.01,.998]).tolist()
    return {"vv":vvroot,"vh":vhroot},scales


def render():
    selected=read(ADMIN/"selected.json")
    scene,_,pieces,geos=project(DAY)
    assert selected["product"]==scene
    cases=selected["cases"]
    for case in cases:
        k,row,col=choose_chart(case,pieces,geos)
        case.update(chart=k,chart_row=row,chart_col=col)
    ids=set(geos); needed={c["chart"] for c in cases}
    roots,scales=polarized_images(ids,needed)
    image_dir=ADMIN/"panels"
    image_dir.mkdir(exist_ok=True)
    axis=(np.arange(256)-127.5)*4
    east,north=np.meshgrid(axis,-axis)
    ledger=[]
    for i,case in enumerate(cases):
        x,y=case["lonlat"]
        trans=Transformer.from_crs(CRS.from_proj4(f"+proj=aeqd +datum=WGS84 +units=m +lat_0={y:.12f} +lon_0={x:.12f}"),4326,always_xy=True)
        lon,lat=trans.transform(east,north)
        g=geos[case["chart"]]
        row,col=fractional(g,lon,lat)
        lat2,lon2=g.geo(row,col)
        assert max(np.max(np.abs(lat-lat2)),np.max(np.abs(lon-lon2)))<1e-8
        data={}
        for pol in ("vv","vh"):
            arr=np.load(roots[pol]/(case["chart"]+".npy"),allow_pickle=False)
            a=map_coordinates(arr,[row,col],order=0,mode="constant",cval=0,prefilter=False)
            valid=a>0
            lo,hi=scales[pol]
            norm=np.clip((20*np.log10(np.maximum(a,1e-8))-lo)/(hi-lo),0,1)
            image=np.repeat(np.rint(255*norm).astype("uint8")[:,:,None],3,axis=2)
            image[~valid]=[100,116,126]
            Image.fromarray(image).save(image_dir/f"{i:03}_{pol}.png",optimize=True)
            data[pol]={"context":float(valid.mean()),"center_256m":float(valid[96:160,96:160].mean())}
        ledger.append(data)
    save(ADMIN/"rendered.json",dict(product=scene,cases=cases,complete=ledger))
    report=dict(bands=["VV","VH"],n_cases=len(cases),n_distinct_charts=len(needed),verified_focus_roster_per_channel=len(ids),
        source_archive_sha256="f0b7e9d5bdde8078b94446240bdd2bff699d0f697d794f1fbe50f72b0fab9245",
        source_kind="published complex64 SLC amplitudes, chronological July 19 development; no synthetic drawing",
        display=dict(north_up=True,view_width_m=1024,center_detail_width_m=256,grid_m=4,
            resampling="nearest native focused sample on a local azimuthal-equidistant grid",
            rendering="fixed 1st/99.8th percentiles of log amplitude across all 364 crops separately per polarization; excludes zero samples; no target overlays",
            display_limits_db_relative_to_DN=scales),
        usable_coverage_by_pol={pol:{zone:dict(min=float(np.min([r[pol][zone] for r in ledger])),
            median=float(np.median([r[pol][zone] for r in ledger]))) for zone in ("context","center_256m")} for pol in roots},
        expert_review="not started")
    save(OUT/"image_quality.json",report)
    print(len(cases),len(needed),report["usable_coverage_by_pol"],flush=True)


if __name__=="__main__":
    render()
