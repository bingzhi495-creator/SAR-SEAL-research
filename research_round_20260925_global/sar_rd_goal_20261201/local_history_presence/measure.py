"""Measure each historical chart's actual search support and collect all eligible pre-existing peak evidence."""
import argparse
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import numpy as np

HERE=Path(__file__).resolve().parent
DAYS=("20200719","20200724","20200824","20200910")


def read(path):return json.loads(path.read_text(encoding="utf8"))
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def setup(project):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path[:0]=[str(project/"denmark_sar_teacher/private/geodeps"),str(HERE.parent/"historical_site_replay"),
                  str(HERE.parent/"within_scene_context"),str(HERE.parent/"native_rd_chart_rerank")]
    import study
    study.scan.geolibs()


def source(day):
    from grid import common
    from study import scan
    from affine import Affine
    if day in DAYS[:2]:
        fields=scan.geometry(day);return fields[5]*Affine.scale(2),fields[-2],fields[-1]
    fields=common(day);return fields[4]*Affine.scale(2),fields[-2],fields[-1]


def campaign(project,data,day):
    from context import masks,bank
    pools=["train","cal"] if day in DAYS[:2] else ["full"]
    maps=[masks(data,day,k) for k in pools]
    h=max(r+v.shape[0] for mp in maps for (r,c),v in mp.items())
    w=max(c+v.shape[1] for mp in maps for (r,c),v in mp.items())
    mask=np.zeros((h,w),bool)
    for mp in maps:
        for (r,c),v in mp.items():
            a=mask[r:r+v.shape[0],c:c+v.shape[1]]
            assert not np.any(a&v)
            a|=v
    calls=np.concatenate([bank(data,day,k) for k in pools])
    rr,cc=calls[:,1:].astype(int).T
    assert mask[rr,cc].all() and len(calls)==len(np.unique(calls[:,1:],axis=0))
    return mask,calls


def supported(mask,r,c):
    valid=(r>=0)&(r<mask.shape[0])&(c>=0)&(c<mask.shape[1])
    return valid & mask[np.clip(r,0,mask.shape[0]-1),np.clip(c,0,mask.shape[1]-1)]


def xyz(lon,lat):
    x,y=np.radians([lon,lat])
    return 6371008.8*np.stack([np.cos(x)*np.cos(y),np.sin(x)*np.cos(y),np.sin(y)],axis=-1)


def main(project,data,cache):
    setup(project)
    import shapely
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    from chart_scores import folder
    from rc_geolocation import ChipGeometry
    from mosaic import inverse_bilinear
    from study import catalogue,veto
    hist,_=catalogue()
    hist_xyz=hist[0].data
    xx,yy,zz=hist_xyz.T
    hlon,hlat=np.degrees([np.arctan2(yy,xx),np.arctan2(zz,np.hypot(xx,yy))])
    hist_pts=shapely.points(hlon,hlat);htree=STRtree(hist_pts)
    flags=veto(hist,hist_xyz)["two_dates"]
    cache.mkdir(parents=True,exist_ok=True)
    totals={}
    for day in DAYS:
        aff,fw,inv=source(day);mask,calls=campaign(project,data,day)
        lon,lat=inv.transform(*(aff*(calls[:,2]+.5,calls[:,1]+.5)))
        earth=xyz(lon,lat)
        vetoed=veto(hist,earth)["two_dates"]
        tree=STRtree(shapely.points(lon,lat))
        with np.load(data/"native_rd_chart_rerank/derived"/f"{day}_verified_chart.npz") as s:
            ids=s["ids"];valid=s["valid"]
        src=folder(project,day);sizes=read(src/"native_shapes.json")
        nominal=[];measured=[];whole_flag=[];indices=[];ptr=[0]
        for k,nonzero in zip(ids,valid):
            metadata=ET.parse(src/"native"/f"DB_OPENSAR_VD_{k}.xml").getroot()
            g=ChipGeometry.from_metadata(metadata,project/"engineering_local/safe_annotations",sizes[str(k)])
            poly=Polygon(np.column_stack((g.longitudes,g.latitudes)))
            hi=htree.query(poly,predicate="covers");whole_flag.append(bool(flags[hi].any()))
            px,py=(~aff)*fw.transform(g.longitudes,g.latitudes)
            rr,cc=np.mgrid[int(np.floor(py.min()))-1:int(np.ceil(py.max()))+2,
                           int(np.floor(px.min()))-1:int(np.ceil(px.max()))+2]
            lo,la=inv.transform(*(aff*(cc+.5,rr+.5)))
            inside=shapely.contains_xy(poly,lo,la)
            n=int(inside.sum());assert n>0
            nominal.append(n)
            if not nonzero:
                measured.append(0);ptr.append(ptr[-1]);continue
            active=inside&supported(mask,rr,cc)
            r,c=inverse_bilinear(g,la[active],lo[active])
            m=int(g.valid(g.pulse(r),c).sum())
            measured.append(m)
            hits=tree.query(poly,predicate="covers")
            r,c=inverse_bilinear(g,lat[hits],lon[hits])
            use=hits[g.valid(g.pulse(r),c)]
            assert m>0 or len(use)==0
            indices.extend(use.tolist());ptr.append(len(indices))
        ww=np.asarray(measured);nn=np.asarray(nominal)
        np.savez_compressed(cache/f"{day}_evidence.npz",key=ids,nominal=nn,measured=ww,
            whole_history=whole_flag,peak_index=indices,ptr=ptr,peak_xyz=earth,score=calls[:,0],vetoed=vetoed)
        totals[day]=dict(charts=len(ids),grid_cells=int(mask.sum()),candidates=len(calls),
            full=int((ww==nn).sum()),partial_90=int(((ww<nn)&(ww>=.9*nn)).sum()),
            partial_under90=int(((ww>0)&(ww<.9*nn)).sum()),zero=int((ww==0).sum()))
        print(day,totals[day],flush=True)
    write(HERE/"coverage.json",totals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["project","data","cache"]:p.add_argument("--"+n,type=Path,required=True)
    main(**vars(p.parse_args()))
