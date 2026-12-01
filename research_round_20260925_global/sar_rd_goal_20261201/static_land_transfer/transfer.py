"""Apply the previous fixed reconstruction to the next complete IW3, retaining GRD slice boundaries."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from shapely import contains_xy, prepare
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

from intake import HERE, LOCAL
sys.path.insert(0,str(HERE.parent/"static_land_2d"))
from registration import focus
from acquire import BUCKET, PRIVATE, save
from range_support import GEO, prescription
from static_profiles import overview, shapefile
from validate_grid import GPS_AT_REF


def select_rule(xml,packets):
    rule=prescription(1,xml)
    old=json.loads((PRIVATE/"packet_1.json").read_text())[0]
    p=packets[0]
    assert all(p[k]==old[k] for k in ("pri","rank","swath_number","range_decimation","tx_pulse_length"))
    origin=p["pri"]*p["rank"]+p["swst"]
    delta=origin-rule["raw_origin"]
    rule["origins"]={name:v+delta for name,v in rule["origins"].items()}
    n=p["samples_per_line"]-round(rule["fs"]*p["tx_pulse_length"])+1
    times=[v["coarse_time"]+v["fine_time"]-GPS_AT_REF for v in packets]
    rule.update(index=4,raw_origin=origin,n=n,times=np.array([times[0],times[len(times)//2],times[-1]]))
    return rule


def real_grd_intensity(url,rows,cols):
    # The COG overview is centered at original sample 4*k+1.5.
    y0,x0=4*(rows//4),4*(cols//4)
    yf,xf=(rows-y0)[:,None]/4,(cols-x0)[None,:]/4
    nearest=overview(url,y0,x0).astype(float)**2
    if not np.any(yf) and not np.any(xf):
        return nearest
    top=(1-xf)*nearest+xf*overview(url,y0,x0+4).astype(float)**2
    bottom=(1-xf)*overview(url,y0+4,x0).astype(float)**2+xf*overview(url,y0+4,x0+4).astype(float)**2
    return (1-yf)*top+yf*bottom


def centres(path,poly,coast,step,measurement_url=None,intensity_reader=real_grd_intensity):
    xml=ET.parse(path)
    records=xml.findall(".//geolocationGridPoint")
    rc=np.array([(int(r.findtext("line")),int(r.findtext("pixel"))) for r in records])
    llh=np.array([[float(r.findtext(k)) for k in ("longitude","latitude","height")] for r in records])
    yr,xr=np.unique(rc[:,0]),np.unique(rc[:,1])
    grid=llh[np.lexsort((rc[:,1],rc[:,0]))].reshape(len(yr),len(xr),3)
    forward=RegularGridInterpolator((yr,xr),grid)
    inverse=LinearNDInterpolator(llh[:,:2],rc)
    edge=np.concatenate([grid[0,:,:2],grid[1:,-1,:2],grid[-1,-2::-1,:2],grid[-2:0:-1,0,:2]])
    intersection=poly.intersection(Polygon(edge))
    if intersection.is_empty or intersection.area<1e-5:
        return None
    # Sample along the boundary as well as at corners for adequate coverage of the mapped rectangle.
    inset=intersection.buffer(-.00002)
    border=[inset.boundary.interpolate(v,normalized=True).coords[0] for v in np.linspace(0,1,100)]
    v=inverse(np.array(border))
    v=v[np.isfinite(v).all(axis=1)]
    dy=step//4
    low=np.maximum(v.min(axis=0)-120,rc.min(axis=0)+dy+4)
    high=np.minimum(v.max(axis=0)+120,rc.max(axis=0)-dy-6)
    line,col=[np.arange(np.ceil(a/step)*step,np.floor(b/step)*step+1,step,dtype=int) for a,b in zip(low,high)]
    sw,=[r for r in xml.findall(".//swathMerge") if r.findtext("swath")=="IW3"]
    bounds=sw.find("swathBoundsList/swathBounds")
    col=col[(col>=int(bounds.findtext("firstRangeSample"))+dy+2)&(col<=int(bounds.findtext("lastRangeSample"))-dy-2)]
    url=measurement_url or BUCKET+"GRD/2024/4/3/IW/DV/"+path.stem+"/measurement/iw-vh.tiff"
    valid=np.ones((len(line),len(col)),dtype=bool)
    points=[]
    obs=[]
    for rowoff,coloff in [(-dy,-dy),(-dy,dy),(dy,-dy),(dy,dy)]:
        rr,cc=np.meshgrid(line+rowoff+1.5,col+coloff+1.5,indexing="ij")
        geo=forward(np.stack((rr,cc),axis=-1))
        lon,lat,h=geo[...,0],geo[...,1],geo[...,2]
        mask=contains_xy(coast,lon,lat)&contains_xy(poly,lon,lat)
        sampled=intensity_reader(url,line+rowoff,col+coloff)
        valid&=mask&(sampled>0)
        lo,la=np.deg2rad(lon),np.deg2rad(lat)
        e2=6.6943799901413165e-3
        radius=6378137/np.sqrt(1-e2*np.sin(la)**2)
        points.append(np.stack([(radius+h)*np.cos(la)*np.cos(lo),(radius+h)*np.cos(la)*np.sin(lo),
                                (radius*(1-e2)+h)*np.sin(la)],axis=-1))
        obs.append(sampled)
    return valid,np.asarray(points)[:,valid,:],np.mean(obs,axis=0),col


def main(step,coast_path):
    features=json.loads(GEO.read_text())["features"]
    current=features[4]
    assert current["properties"]["swath"]=="IW3" and features[1]["properties"]["swath"]=="IW3"
    assert all(f["properties"]["swath"]!="IW3" for f in features[2:4])
    poly=shape(current["geometry"])
    prepare(poly)
    area=poly.envelope.buffer(.03)
    with shapefile.Reader(str(coast_path)) as reader:
        coast=unary_union([shape(s.__geo_interface__).intersection(area) for s in reader.iterShapes() if box(*s.bbox).intersects(area)])
    prepare(coast)
    packets=json.loads((LOCAL/"timing.json").read_text())
    rc=np.load(LOCAL/"native_rc.npy",mmap_mode="r")
    parts=[]
    for path in sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml")):
        dest=LOCAL/f"land_{step}_{path.stem[-4:]}.npz"
        if dest.exists():
            data=np.load(dest)
            parts.append(dict(parent=path.stem,land_cells=int(np.isfinite(data["reference"]).sum())))
            continue
        data=centres(path,poly,coast,step)
        if data is None:
            continue
        valid,xyz,ref,cols=data
        if not valid.any():
            continue
        xml=ET.parse(path)
        rule=select_rule(xml,packets)
        assert rc.shape==(1410,rule["n"])
        power=focus(xyz,rc,rule,float(xml.findtext(".//radarFrequency")),packets=packets)
        imgs=np.full((2,*valid.shape),np.nan)
        imgs[:,valid]=power
        ref[~valid]=np.nan
        np.savez(dest,reference=ref,positive=imgs[0],negative=imgs[1],cols=cols)
        parts.append(dict(parent=path.stem,land_cells=int(valid.sum())))
    assert len(parts)==2,parts
    save(HERE/f"geometry_{step*10}.json",dict(group=4,step_m_approx=step*10,slices=parts,
         cell_rule="all four subpoints are contained in the observed IW3 and land; cut at each GRD boundary"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step_pixels",type=int,choices=[12,32])
    p.add_argument("natural_earth_land",type=Path)
    a=p.parse_args()
    main(a.step_pixels,a.natural_earth_land)
