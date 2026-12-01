"""Geocode a fixed dense historical focused teacher onto object-free RD measurement headers."""
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import re
import sys

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
TRAIN="20200719"
TEST="20200724"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path,record):
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")


def paths(day):
    if day==TRAIN:
        fp=ROOT/"third_development_footprint/additional"/day/"private"
        sig=ROOT/"third_development_signal/additional"/day/"private"
    elif day==TEST:
        fp=sig=ROOT/"later_acquisitions"/day/"private"
    else:
        raise ValueError("This experiment is limited to two registered development acquisitions.")
    return fp,sig,sig/"images"


def aligned_fields():
    sys.path.insert(0,str(ROOT/"denmark_sar_teacher/private/geodeps"))
    from affine import Affine
    from pyproj import Transformer
    sys.path.insert(0,str(ROOT))
    from rc_geolocation import ChipGeometry
    work=ROOT/"teacher_cohort_overlap/private"/TRAIN/"official"
    fp,signal,_=paths(TRAIN)
    keys=sorted(read(fp/"selection.json")["chart_ids"],key=int)
    assert len(keys)==364
    geometry_fields={"metadata","SARData","SARProduct","SLCSwath","ProcessingData","Corner_Coord",
                     "SARData_Line","SARData_Sample","Latitude","Longitude"}
    native={re.search(r"VD_(\d+)_rescaled",p.name)[1]:p for p in (signal/"native").glob("*-vh-*-VD_*_rescaled.npy")}
    assert set(native)==set(keys)
    info=read(work/"image.json")
    inv=~Affine(*info["affine"])
    convert=Transformer.from_crs(4326,info["epsg"],always_xy=True)
    center,vessel,vv,vh=[np.load(work/(name+".npy"),mmap_mode="r") for name in ("center","vessel","VV_physical","VH_physical")]
    assert vv.dtype==vh.dtype==bool and center.dtype==vessel.dtype==np.uint8
    row,col=np.meshgrid(np.arange(256)*2+.5,np.arange(256)*2+.5,indexing="ij")
    folders=LOCAL/"soft"
    folders.mkdir(parents=True,exist_ok=True)
    strata=defaultdict(list)
    counts=Counter()
    sums=[]
    usable=[]
    masks=[]
    for i,key in enumerate(keys):
        header=ET.parse(signal/"native"/("DB_OPENSAR_VD_"+key+".xml")).getroot()
        assert {n.tag for n in header.iter()}==geometry_fields
        geom=ChipGeometry.from_metadata(header,ROOT/"engineering_local/safe_annotations",
                                       np.load(native[key],allow_pickle=False,mmap_mode="r").shape)
        lat,lon=geom.geo(row,col)
        east,north=convert.transform(lon,lat)
        px,py=inv*(east,north)
        px,py=px-.5,py-.5
        x0,y0=max(0,int(np.floor(px.min()))-2),max(0,int(np.floor(py.min()))-2)
        x1,y1=min(vv.shape[1],int(np.ceil(px.max()))+3),min(vv.shape[0],int(np.ceil(py.max()))+3)
        soft=np.zeros(row.shape,np.float32)
        mask=np.zeros(row.shape,bool)
        if x0<x1 and y0<y1:
            patch=np.s_[y0:y1,x0:x1]
            physical=vv[patch]&vh[patch]
            mixed=center[patch].astype(np.float32)*vessel[patch]/(255.**2)
            mixed[~physical]=0.
            coords=np.stack((py-y0,px-x0))
            soft=map_coordinates(maximum_filter(mixed,size=3,mode="constant"),coords,order=1,mode="constant",prefilter=False)
            mask=map_coordinates(physical.astype(np.uint8),coords,order=0,mode="constant",prefilter=False).astype(bool)
            mask&=geom.valid(geom.pulse(row),col)
            soft[~mask]=0.
        np.savez_compressed(folders/(key+".npz"),soft=soft.astype(np.float16),valid=mask)
        spans=[np.fromstring(header.findtext(".//"+s),sep=" ",dtype=int) for s in ("SARData_Line","SARData_Sample")]
        polygon=Polygon(zip(geom.longitudes,geom.latitudes))
        if mask.any():
            strata[header.findtext(".//SLCSwath")].append((len(usable),spans[0].min(),spans[0].max(),spans[1].min(),spans[1].max(),polygon))
            usable.append(key)
            masks.append(np.packbits(mask))
        counts.update(valid_grid=int(mask.sum()),positive_teacher_grid=int(np.count_nonzero(soft)),charts_any_response=int(soft.max()>0),
                      charts_joint_teacher_above_100_over_255=int(soft.max()>100/255))
        sums.append(int(mask.sum()))
    rng=np.random.default_rng(43)
    permutation=np.full(len(usable),-1)
    for swath,items in sorted(strata.items()):
        index,y0,y1,x0,x1=np.array([z[:5] for z in items]).T
        allowed=(y1[:,None]<y0)|(y0[:,None]>y1)|(x1[:,None]<x0)|(x0[:,None]>x1)
        for i,item in enumerate(items):
            for j,other in enumerate(items):
                if allowed[i,j] and (item[5].intersects(other[5]) or not np.bitwise_and(masks[item[0]],masks[other[0]]).any()):
                    allowed[i,j]=False
        costs=rng.random(allowed.shape)
        costs[~allowed]=1e6
        left,right=linear_sum_assignment(costs)
        assert np.all(allowed[left,right])
        permutation[index[left]]=index[right]
    assert np.all(permutation!=np.arange(len(usable))) and len(set(permutation))==len(usable)
    save(LOCAL/"mapping.json",dict(keys=usable,permutation=permutation.tolist()))
    save(OUT/"registration.json",dict(day=TRAIN,charts=len(keys),cells_per_chart=65536,counts=dict(counts),
        positive_linear_valid_grid_minimum=int(min(sums)),positive_linear_valid_grid_median=float(np.median(sums)),
        strata_with_observed_support={s:len(z) for s,z in strata.items()},disjoint_assigned_charts=len(permutation),
        charts_no_observed_support=len(keys)-len(usable),
        teacher_source="archived public single model; same-date focused image, 3x3 max then bilinear",
        read_object_annotation_fields=0))


if __name__=="__main__":
    aligned_fields()
