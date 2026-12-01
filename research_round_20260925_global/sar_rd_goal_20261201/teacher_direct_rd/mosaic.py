"""Fit the frozen two-band quantile map on July 19 and assemble a metric RD-only image on July 24."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import map_coordinates

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
sys.path.insert(0,str(ROOT/"denmark_sar_teacher/private/geodeps"))
from affine import Affine
from pyproj import Transformer
sys.path.insert(0,str(ROOT))
from rc_geolocation import ChipGeometry

TRAIN="20200719"
TEST="20200724"
POLS=("VV","VH")
PROBS=np.unique(np.concatenate((np.linspace(0,1,1001),[.00001,.0001,.9999,.99999])))


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def sources(day):
    if day==TRAIN:
        coverage=ROOT/"third_development_footprint/additional"/day/"private"
        data=ROOT/"third_development_signal/additional"/day/"private"
        vv=ROOT/"early_dual_inputs/private/extra"/day/"vv"
    elif day==TEST:
        coverage=data=ROOT/"later_acquisitions"/day/"private"
        vv=ROOT/"later_polar_transfer/private"/day/"vv"
    else:
        raise ValueError("Unsupported date")
    return coverage,data,vv


def focused_path(day):
    return ROOT/"teacher_cohort_overlap/private"/day/"official"


def inverse_bilinear(geo,lat,lon):
    # Corner order is (upper left, upper right, lower right, lower left).
    lat0,lon0=geo.latitudes,geo.longitudes
    aa,ab,ac=lat0[1]-lat0[0],lat0[3]-lat0[0],lat0[0]-lat0[1]+lat0[2]-lat0[3]
    ba,bb,bc=lon0[1]-lon0[0],lon0[3]-lon0[0],lon0[0]-lon0[1]+lon0[2]-lon0[3]
    dy,dx=lat-lat0[0],lon-lon0[0]
    det=aa*bb-ab*ba
    u,v=(bb*dy-ab*dx)/det,(aa*dx-ba*dy)/det
    for _ in range(2):
        da=aa*u+ab*v+ac*u*v-dy
        db=ba*u+bb*v+bc*u*v-dx
        a,b,c,d=aa+ac*v,ab+ac*u,ba+bc*v,bb+bc*u
        determinant=a*d-b*c
        u,v=u-(d*da-b*db)/determinant,v-(a*db-c*da)/determinant
    return v*511,u*511


def observations(day,stride,reverse=False):
    cover,source,vv=sources(day)
    names=sorted(load(cover/"selection.json")["chart_ids"],key=int)
    dims=load(source/"native_shapes.json")
    if (len(names),set(names)==set(dims))!=((364 if day==TRAIN else 379),True):
        raise ValueError("Unexpected RD raster membership")
    meta=load(focused_path(day)/"image.json")
    grid=Affine(*meta["affine"])
    if (grid.a,grid.b,grid.d,grid.e)!=(10,0,0,-10):
        raise ValueError("Expected north-up ten-metre UTM")
    to_utm=Transformer.from_crs(4326,meta["epsg"],always_xy=True)
    to_ll=Transformer.from_crs(meta["epsg"],4326,always_xy=True)
    height,width=meta["shape"]
    native_grid=np.indices((512,512))
    allowed={"metadata","SARData","SARProduct","SLCSwath","ProcessingData","Corner_Coord",
             "SARData_Line","SARData_Sample","Latitude","Longitude"}
    sequence=list(enumerate(names))
    if reverse:
        sequence.reverse()
    for n,key in sequence:
        head=ET.parse(source/"native"/("DB_OPENSAR_VD_"+key+".xml")).getroot()
        if {v.tag for v in head.iter()}!=allowed:
            raise ValueError("Expected geometry-only input")
        geo=ChipGeometry.from_metadata(head,ROOT/"engineering_local/safe_annotations",dims[key])
        raw=[np.load(p/(key+".npy"),allow_pickle=False) for p in (vv,source/"images")]
        valid=geo.valid(geo.pulse(native_grid[0]),native_grid[1])
        for pol in raw:
            if pol.shape!=(512,512) or not np.isfinite(pol).all() or pol.min()<0:
                raise ValueError("Invalid projected amplitude")
            valid&=pol>0
        if not valid.any():
            yield n,None
            continue
        x,y=(~grid)*to_utm.transform(geo.longitudes,geo.latitudes)
        y0=max(0,(int(np.floor(y.min()))-2)//stride*stride)
        x0=max(0,(int(np.floor(x.min()))-2)//stride*stride)
        ys=np.arange(y0,min(height,int(np.ceil(y.max()))+3),stride)
        xs=np.arange(x0,min(width,int(np.ceil(x.max()))+3),stride)
        xx,yy=np.meshgrid(xs,ys)
        lon,lat=to_ll.transform(*(grid*(xx+.5,yy+.5)))
        row,col=inverse_bilinear(geo,lat,lon)
        iy=np.clip(np.floor(row).astype(int),0,510)
        ix=np.clip(np.floor(col).astype(int),0,510)
        eligible=(row>=0)&(row<511)&(col>=0)&(col<511)
        eligible&=valid[iy,ix]&valid[iy+1,ix]&valid[iy,ix+1]&valid[iy+1,ix+1]
        if not eligible.any():
            yield n,None
            continue
        row,col=row[eligible],col[eligible]
        y,x=yy[eligible],xx[eligible]
        latitude,longitude=geo.geo(row[::64],col[::64])
        check_e,check_n=to_utm.transform(longitude,latitude)
        check_x,check_y=(~grid)*(check_e,check_n)
        if np.max(np.hypot(check_x-x[::64]-.5,check_y-y[::64]-.5))>.01:
            raise ValueError("Subpixel inversion failed its forward roundtrip")
        margin=(1+np.floor(64*np.minimum.reduce((row,col,511-row,511-col)))).astype(np.uint16)
        amplitudes=[map_coordinates(band,[row,col],order=1,prefilter=False) for band in raw]
        yield n,(y,x,margin,amplitudes)


def quantiles():
    master=focused_path(TRAIN)
    focus=[np.load(master/(p+"_dB.npy"),mmap_mode="r") for p in POLS]
    support=[np.load(master/(p+"_physical.npy"),mmap_mode="r") for p in POLS]
    width=focus[0].shape[1]
    records=[]
    used=0
    for n,block in observations(TRAIN,8):
        if block is None:
            continue
        y,x,margin,amps=block
        valid=support[0][y,x]&support[1][y,x]
        if valid.any():
            used+=1
            y,x=y[valid],x[valid]
            records.append((y*width+x,margin[valid],np.full(len(y),n),*[a[valid] for a in amps],*[f[y,x] for f in focus]))
    index,margin,number,vv,vh,fvv,fvh=[np.concatenate(q) for q in zip(*records)]
    order=np.lexsort((number,-margin.astype(int),index))
    keep=order[np.r_[True,np.diff(index[order])!=0]]
    report=dict(day=TRAIN,stride_m=80,charts_seen=364,charts_with_observed_samples=used,
                overlap_inclusive_samples=len(index),unique_geographic_centres=len(keep),quantiles=PROBS.tolist(),bands={})
    for pol,amp,db in zip(POLS,(vv,vh),(fvv,fvh)):
        if not ((amp[keep]>0).all() and (db[keep]!=-32768).all()):
            raise ValueError("Missing paired observation")
        report["bands"][pol]=dict(rd_log_amplitude=np.quantile(20*np.log10(amp[keep]),PROBS).tolist(),
                                 focus_db=np.quantile(db[keep].astype(np.float32),PROBS).tolist())
    save(OUT/"calibration.json",report)


def new_array(path,shape,dtype):
    if path.exists():
        raise FileExistsError("Refusing to mix new and prior trial outputs: "+path.name)
    return np.lib.format.open_memmap(path,mode="w+",shape=shape,dtype=dtype)


def project():
    spec=load(OUT/"calibration.json")
    if spec["day"]!=TRAIN:
        raise ValueError("Radiometric map must use the earlier day only")
    work=LOCAL/TEST
    work.mkdir(parents=True,exist_ok=True)
    meta=load(focused_path(TEST)/"image.json")
    shape=tuple(meta["shape"])
    priority=new_array(work/"support.npy",shape,np.uint16)
    bands=[new_array(work/(p+"_dB.npy"),shape,np.float16) for p in POLS]
    # Unwritten floating pixels are zero; the separate support controls missing-data normalization.
    used=0
    for n,block in observations(TEST,1):
        if block is None:
            continue
        used+=1
        y,x,margin,amps=block
        keep=margin>priority[y,x]
        y,x=y[keep],x[keep]
        priority[y,x]=margin[keep]
        for p,amp,out in zip(POLS,amps,bands):
            knots=spec["bands"][p]
            xx,first=np.unique(knots["rd_log_amplitude"],return_index=True)
            target=np.array(knots["focus_db"])[first]
            out[y,x]=np.rint(np.interp(20*np.log10(amp[keep]),xx,target)).astype(np.float16)
        if (n+1)%60==0:
            print("charts",n+1,flush=True)
    priority.flush()
    for out in bands:
        out.flush()
    counts=sum(np.count_nonzero(priority[y:y+128]) for y in range(0,shape[0],128))
    save(OUT/"mosaic.json",dict(day=TEST,registered_charts=379,charts_with_dual_support=used,
         unique_supported_grid_centres=int(counts),shape=list(shape),grid_epsg=meta["epsg"],spacing_m=10,
         geometry_max_roundtrip_checked_utm_pixel=.01,test_focused_amplitudes_read=0,weight_updates=0))


def unmapped():
    work=LOCAL/TEST
    folder=work/"raw"
    folder.mkdir(exist_ok=True)
    priority=np.load(work/"support.npy",mmap_mode="r")
    bands=[new_array(folder/(p+"_dB.npy"),priority.shape,np.float16) for p in POLS]
    for _,block in observations(TEST,1,reverse=True):
        if block is None:
            continue
        y,x,margin,amps=block
        # Reverse order writes the earliest source last at exact ties, matching the main mosaic.
        keep=margin==priority[y,x]
        for amp,out in zip(amps,bands):
            out[y[keep],x[keep]]=np.rint(20*np.log10(amp[keep])).astype(np.float16)
    for out in bands:
        out.flush()
    save(OUT/"raw_mosaic.json",dict(day=TEST,same_support_as="mosaic.json",mapping="round(20*log10(projected_RD_amplitude))",
         calibrated_sigma0=False,rounding_matches_calibrated_branch=True,test_focused_amplitudes_read=0,weight_updates=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["calibrate","project","raw"])
    stage=cli.parse_args().stage
    if stage=="calibrate":
        quantiles()
    elif stage=="project":
        project()
    else:
        unmapped()
