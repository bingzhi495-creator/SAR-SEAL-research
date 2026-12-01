"""Place a complete historical IW3 echo over fixed land using two-way time and propagation phase."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from shapely import contains_xy, prepare
from shapely.geometry import box, shape
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
LOCAL.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/"range_grid_validation"))
from acquire import PRIVATE, BUCKET, save
from range_support import GEO, prescription
from static_profiles import overview, shapefile
from validate_grid import C, GPS_AT_REF, precise_orbit


def grid_and_reference(xml,path,polygon,coast_path):
    grids=xml.findall(".//geolocationGridPoint")
    rc=np.array([(int(g.findtext("line")),int(g.findtext("pixel"))) for g in grids])
    coords=np.array([[float(g.findtext(k)) for k in ("longitude","latitude","height")] for g in grids])
    rows,cols=np.unique(rc[:,0]),np.unique(rc[:,1])
    order=np.lexsort((rc[:,1],rc[:,0]))
    forward=RegularGridInterpolator((rows,cols),coords[order].reshape(len(rows),len(cols),3))
    corners=LinearNDInterpolator(coords[:,:2],rc)(np.array(polygon.exterior.coords))
    assert np.isfinite(corners).all()
    low=np.maximum(corners.min(axis=0)-50,rc.min(axis=0)+10)
    high=np.minimum(corners.max(axis=0)+50,rc.max(axis=0)-10)
    line,pixel=[np.arange(np.ceil(a/32)*32,np.floor(b/32)*32+1,32,dtype=int) for a,b in zip(low,high)]
    merge,=[m for m in xml.findall(".//swathMerge") if m.findtext("swath")=="IW3"]
    bounds=merge.find("swathBoundsList/swathBounds")
    pixel=pixel[(pixel>=int(bounds.findtext("firstRangeSample"))+9)&(pixel<=int(bounds.findtext("lastRangeSample"))-9)]
    area=polygon.envelope.buffer(.03)
    with shapefile.Reader(str(coast_path)) as reader:
        coast=unary_union([shape(s.__geo_interface__).intersection(area) for s in reader.iterShapes() if box(*s.bbox).intersects(area)])
    prepare(coast)
    prepare(polygon)
    usable=np.ones((len(line),len(pixel)),bool)
    xyzs=[]
    powers=[]
    url=BUCKET+"GRD/2024/4/3/IW/DV/"+path.stem+"/measurement/iw-vh.tiff"
    for dy,dx in ((-8,-8),(-8,8),(8,-8),(8,8)):
        rr,cc=np.meshgrid(line+dy+1.5,pixel+dx+1.5,indexing="ij")
        llh=forward(np.stack([rr,cc],axis=-1))
        lon,lat,height=llh[...,0],llh[...,1],llh[...,2]
        land=contains_xy(coast,lon,lat)&contains_xy(polygon,lon,lat)
        image=overview(url,line+dy,pixel+dx)
        usable&=land&(image>0)
        lo,la=np.deg2rad(lon),np.deg2rad(lat)
        e2=6.6943799901413165e-3
        radius=6378137/np.sqrt(1-e2*np.sin(la)**2)
        xyz=np.stack([(radius+height)*np.cos(la)*np.cos(lo),(radius+height)*np.cos(la)*np.sin(lo),
                      (radius*(1-e2)+height)*np.sin(la)],axis=-1)
        xyzs.append(xyz)
        powers.append(image.astype(float)**2)
    return usable,np.asarray(xyzs)[:,usable,:],np.mean(powers,axis=0)


def focus(xyz,signal,rule,frequency,packets=None):
    pts=xyz.reshape(-1,3)
    if packets is None:
        packets=json.loads((PRIVATE/"packet_1.json").read_text())
    recv=np.array([r["coarse_time"]+r["fine_time"]-GPS_AT_REF for r in packets])
    orbit=precise_orbit()
    tx=orbit(recv-rule["raw_origin"])
    nominal_rx=orbit(recv)
    velocity=orbit(recv,1)
    n,m=signal.shape
    assert n==len(recv)==1410 and m==rule["n"]
    starts=np.arange(0,n,96)
    w=np.concatenate([np.hanning(min(96,n-s)) for s in starts])
    norms=np.add.reduceat(w*w,starts)
    out=np.zeros((2,len(pts)))
    origin=rule["origins"]["physical_nominal"]
    for k in range(0,len(pts),192):
        p=pts[k:k+192]
        delta=p[:,None,:]-tx
        near=np.sqrt(np.einsum("ijk,ijk->ij",delta,delta))
        time_delta=2*near/C-rule["raw_origin"]
        rec_delta=p[:,None,:]-nominal_rx-velocity*time_delta[:,:,None]
        path=near+np.sqrt(np.einsum("ijk,ijk->ij",rec_delta,rec_delta))
        cols=(path/C-origin)*rule["fs"]
        floor=np.floor(cols).astype(int)
        valid=(floor>=0)&(floor<m-1)
        safe=np.clip(floor,0,m-2)
        frac=cols-floor
        values=(1-frac)*signal[np.arange(n),safe]+frac*signal[np.arange(n),safe+1]
        values*=valid*w
        phase=np.exp(2j*np.pi*(frequency/C)*(path-path[:,[n//2]]))
        for j,rot in enumerate((phase,phase.conjugate())):
            looks=np.add.reduceat(values*rot,starts,axis=1)
            out[j,k:k+len(p)]=(np.abs(looks)**2/norms).mean(axis=1)
    return out.reshape(2,*xyz.shape[:2]).mean(axis=1)


def main(coast_path,intake_path):
    patch=LOCAL/"land_images.npz"
    if patch.exists():
        raise FileExistsError("The existing static reconstruction is retained; run the scoring step to replay.")
    path=sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml"))[0]
    xml=ET.parse(path)
    rule=prescription(1,xml)
    f=json.loads(GEO.read_text())["features"][1]
    assert f["properties"]["swath"]=="IW3"
    mask,xyz,reference=grid_and_reference(xml,path,shape(f["geometry"]),coast_path)
    measured=np.load(intake_path/"iw3_burst1_native_rc.npy",mmap_mode="r")
    freq=float(xml.findtext(".//radarFrequency"))
    power=focus(xyz,measured,rule,freq)
    images=np.full((2,*mask.shape),np.nan)
    images[:,mask]=power
    reference[~mask]=np.nan
    np.savez(patch,reference=reference,positive_phase=images[0],negative_phase=images[1])
    save(HERE/"geometry.json",dict(land_centres=int(mask.sum()),matrix_shape=list(mask.shape),
         ground_grid_spacing_approx_m=320,sampled_subpoints_per_cell=4,pulses=len(measured),
         subaperture_pulses=96,last_subaperture_pulses=len(measured)%96,
         radar_carrier_hz=freq,azimuth_steering_rate_degrees_per_s=float(xml.findtext(".//azimuthSteeringRate")),
         interpolation="Two-way space-time range with Hermite precise orbit and fractional native-column interpolation",
         reference="same-pass GRD VH amplitude-squared sampled at 40 m overview at the four fixed subpoints per cell"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("natural_earth_land",type=Path)
    p.add_argument("baseline_intake",type=Path)
    a=p.parse_args()
    main(a.natural_earth_land,a.baseline_intake)
