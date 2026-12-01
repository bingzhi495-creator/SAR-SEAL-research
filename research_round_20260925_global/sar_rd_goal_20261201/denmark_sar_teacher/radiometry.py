"""Post-hoc radiometry and fixed heatmap response checks without altering the operating point."""
from pathlib import Path
from zipfile import ZipFile
import json
import argparse
import sys

import numpy as np
import shapely
from shapely.geometry import box
from shapely.ops import transform
from evaluate import HERE,BASE,Transformer
sys.path.insert(0,str(HERE.parent/"tools_local"))
sys.path.insert(0,str(HERE.parent/"denmark_focused_control"))
from offset import water_mask
from make_searchable_sea import TO_DEGREES,gshhg_layer


def distribution(values):
    arr=np.asarray(values,np.float64)
    return dict(samples=len(arr),mean=float(arr.mean()),std=float(arr.std()),median=float(np.median(arr)),minimum=float(arr.min()),
                le_minus49_count=int(np.count_nonzero(arr<=-49)),le_minus49_fraction=float(np.mean(arr<=-49)),
                exactly_minus50_count=int(np.count_nonzero(arr==-50)),exactly_minus50_fraction=float(np.mean(arr==-50)),
                le_minus80_count=int(np.count_nonzero(arr<=-80)),le_minus80_fraction=float(np.mean(arr<=-80)),
                exactly_minus100_count=int(np.count_nonzero(arr==-100)),exactly_minus100_fraction=float(np.mean(arr==-100)))


def main(work,image_info,output):
    info=json.loads(image_info.read_text())
    a,_,c,_,e,f=info["affine"]
    vv,vh,heat=[np.load(work/n,mmap_mode="r") for n in ("VV_dB.npy","VH_dB.npy","center.npy")]
    masks=[np.load(work/f"{p}_physical.npy",mmap_mode="r") for p in ("VV","VH")]
    utm_geo=Transformer.from_crs(info["epsg"],4326,always_xy=True)
    geo_utm=Transformer.from_crs(4326,info["epsg"],always_xy=True)
    iy,ix=np.mgrid[0:vv.shape[0]:47,0:vv.shape[1]:47]
    lon,lat=utm_geo.transform(c+a*(ix+.5),f+e*(iy+.5))
    bounds=(lon.min()-.05,lat.min()-.05,lon.max()+.05,lat.max()+.05)
    ne=water_mask(bounds).context
    with ZipFile(HERE.parent/"engineering_local/gshhg-shp-2.3.7.zip") as arc:
        fine=transform(TO_DEGREES,gshhg_layer(arc,"f",1,box(*bounds)))
    points=shapely.points(lon,lat)
    for coast in (ne,fine):shapely.prepare(coast)
    water=~shapely.covers(ne,points)&~shapely.covers(fine,points)
    file_valid=(vv[iy,ix]!=-32768)&(vh[iy,ix]!=-32768)
    valid=file_valid&masks[0][iy,ix]&masks[1][iy,ix]
    out=dict(stride_pixels=47,rule="top-left origin, positive linear support in both channels, both independent coastline layers agree",
             independent_grid_samples=int(iy.size),file_valid=int(file_valid.sum()),dual_valid=int(valid.sum()),dual_valid_ocean=int((valid&water).sum()))
    for name,p in (("VV",vv),("VH",vh)):
        cells=p[iy,ix]
        out[name]=dict(all_valid=distribution(cells[valid]),joint_coast_water=distribution(cells[valid&water]))
    out["references"]={}
    for sec in (30,60):
        rec=json.loads((HERE.parent/f"denmark_focused_control/private/anonymous_{sec}.json").read_text())
        collected=[[],[]]
        maxima=[]
        for _,(lo,la) in rec:
            east,north=geo_utm.transform(lo,la)
            rx,ry=(east-c)/a,(north-f)/e
            x,y=int(np.floor(rx)),int(np.floor(ry))
            yy,xx=np.mgrid[y-21:y+22,x-21:x+22]
            circle=((xx+.5-rx)**2+(yy+.5-ry)**2)<=20**2
            yy,xx=yy[circle],xx[circle]
            if not np.all((yy>=0)&(xx>=0)&(yy<vv.shape[0])&(xx<vv.shape[1])):continue
            bands=[p[yy,xx] for p in (vv,vh)]
            if any(np.any(z==-32768) for z in bands):continue
            if not all(mask[yy,xx].all() for mask in masks):continue
            for group,values in zip(collected,bands):group.append(values)
            maxima.append(int(heat[yy,xx].max()))
        row=dict(full_200m_references=len(maxima),
                 raw_center_uint8_max_in_each_200m=dict(
                     minimum=int(np.min(maxima)),median=float(np.median(maxima)),maximum=int(np.max(maxima)),
                     counts_in_0_24_25_49_50_74_75_100_above100=np.histogram(maxima,bins=[0,25,50,75,101,256])[0].tolist()))
        for name,values in zip(("VV","VH"),collected):
            row[name]=distribution(np.concatenate(values))
            row[name]["neighborhoods_with_any_le_minus80"]=sum(bool(np.any(z<=-80)) for z in values)
            row[name]["neighborhoods_with_any_exactly_minus100"]=sum(bool(np.any(z==-100)) for z in values)
        out["references"][str(sec)]=row
    output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=BASE/"production")
    p.add_argument("--image-info",type=Path,default=HERE/"image.json")
    p.add_argument("--output",type=Path,default=HERE/"radiometry.json")
    args=p.parse_args()
    main(args.work,args.image_info,args.output)
