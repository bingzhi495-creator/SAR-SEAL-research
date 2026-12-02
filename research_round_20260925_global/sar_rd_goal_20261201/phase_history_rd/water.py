"""Partition measured common plane cells by official water polygons and lock anonymous sea alerts."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import requests
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import shapefile
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
SHORE="https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/"
CHANNELS=("rd","opposite_rd","frequency_shift_rd","short_aperture","inverse_phase_aperture","focused")


def water_mask(cache,counties):
    parts=[];data={}
    with requests.Session() as s:
        s.auth=lambda r:r
        for c in counties:
            base=f"tl_2024_{c}_areawater"
            name=cache/(base+".zip")
            if not name.exists():
                r=s.get(SHORE+name.name,timeout=20);r.raise_for_status();name.write_bytes(r.content)
            with ZipFile(name) as archive:
                assert archive.testzip() is None
                crs=archive.read(base+".prj").decode()
                assert "NAD_1983" in crs or "North_American_1983" in crs
                reader=shapefile.Reader(shp=BytesIO(archive.read(base+".shp")),shx=BytesIO(archive.read(base+".shx")))
                polys=[shapely.make_valid(shape(r.__geo_interface__)) for r in reader.iterShapes()]
                data[c]=dict(archive_bytes=name.stat().st_size,water_polygons=len(polys))
                parts.extend(polys)
    domain=unary_union(parts)
    assert domain.is_valid
    shapely.prepare(domain)
    return domain,data


def correlation(columns,selected):
    return {k:float(spearmanr(v[selected],columns["focused"][selected]).statistic)
            for k,v in columns.items() if k!="focused"}


def lock(args):
    root=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
    sys.path.insert(0,str(root/"denmark_rd_blind_search"))
    from search import ring_sum,score_grid
    with np.load(args.plane,allow_pickle=False) as z:
        fields={k:z[k] for k in CHANNELS}
        xyz=z["xyz"];basis=z["basis"];step=float(z["spacing"])
        valid=z["active"]&np.logical_and.reduce([np.isfinite(a)&(a>0) for a in fields.values()])
    cache=args.output_dir or args.plane.parent
    cache.mkdir(parents=True,exist_ok=True)
    polygon,source=water_mask(args.water_cache or args.plane.parent,args.counties)
    ll=Transformer.from_crs(4978,4269,always_xy=True)
    flags=[]
    for va in (-1,1):
        for vb in (-1,1):
            shifted=xyz+(va*basis[0]+vb*basis[1])*step/4
            x,y,_=ll.transform(*np.moveaxis(shifted,-1,0))
            flags.append(shapely.contains_xy(polygon,x,y))
    wet=valid&np.logical_and.reduce(flags)
    dry=valid&~np.logical_or.reduce(flags)
    classes={"water":wet,"outside_water_polygons":dry,"mixed":valid&~(wet|dry)}
    point=Transformer.from_crs(4978,args.epsg,always_xy=True)
    x,y,_=point.transform(*np.moveaxis(xyz,-1,0))
    summary={};masks={}
    for name,mask in classes.items():
        count=ring_sum(mask.astype("i4"))
        core=mask&(count>=36)
        local={k:score_grid(v,mask,core,count) for k,v in fields.items()}
        keep=core&np.logical_and.reduce([np.isfinite(v) for v in local.values()])
        summary[name]=dict(samples=int(mask.sum()),local_background_cells=int(keep.sum()),
            nominal_planar_cell_area_km2=float(mask.sum()*step*step/1e6),
            raw_intensity_correlation=correlation(fields,mask) if mask.sum()>2 else None,
            local_contrast_correlation=correlation(local,keep) if keep.sum()>2 else None)
        if name!="water":continue
        masks=local
        main=core
    rows={}
    alarms={}
    for k,field in masks.items():
        peak=main&(field>0)&(field==ndimage.maximum_filter(field,3,mode="constant",cval=-np.inf))
        rr,cc=np.nonzero(peak)
        coords=np.column_stack((x[peak],y[peak]))
        scores=field[peak]
        tree=cKDTree(coords)
        keep=[];excluded=set()
        for i in np.lexsort((cc,rr,-scores)):
            if i in excluded:continue
            keep.append(i)
            excluded.update(tree.query_ball_point(coords[i],r=120.))
        out=np.column_stack((scores,coords))[keep]
        for name,group in (("cap5",out[:5]),("cap20",out[:20]),("z4",out[out[:,0]>=4])):
            rows[f"{k}__{name}"]=group
        alarms[k]=dict(local_maxima=len(rr),after_fixed_120m_deduplication=len(out),
                       cap5=min(len(out),5),cap20=min(len(out),20),z4=int((out[:,0]>=4).sum()))
    path=cache/"water_blind.npz"
    np.savez_compressed(path,**rows)
    np.savez_compressed(cache/"water_domain.npz",center_x=x,center_y=y,water=wet,scoreable=main)
    result=dict(census_archives=source,classes=summary,conservative_water_four_quarters=True,
         n_water_centres_with_36_background=int(main.sum()),water_area_from_eligible_cells_km2=float(main.sum()*step*step/1e6),
         frozen_no_labels=True,alarms=alarms,positions_sha256=sha256(path.read_bytes()).hexdigest(),
         coordinate_projection=f"EPSG:{args.epsg}")
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("plane",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--water-cache",type=Path)
    p.add_argument("--counties",nargs="+",default=("13051","45053"))
    p.add_argument("--epsg",type=int,default=32617)
    p.add_argument("--output-dir",type=Path)
    lock(p.parse_args())
