"""Use the matched IW1 or IW2 product bounds, transmitter timing and polarization-specific delay."""
from functools import lru_cache
from xml.etree import ElementTree as ET
import re
import sys
import numpy as np
from scipy.interpolate import LinearNDInterpolator,RegularGridInterpolator
import shapely
from shapely.geometry import Polygon

from intake_physical import CACHE,HERE,ROOT,read
from sensor_fi import annotation_files,geo,setup_helpers,S3,BASE


def prescription(packets,xml,swath):
    setup_helpers()
    doc=ET.parse(xml);p=packets[0]
    number,dec,ratio={"IW1":(10,8,3/7),"IW2":(11,11,4/11)}[swath]
    fs=4*37.53472224e6*ratio
    assert all(v["swath_number"]==number and v["range_decimation"]==dec and v["rank"]==p["rank"] and v["pri"]==p["pri"] and v["swst"]==p["swst"] for v in packets)
    members=set(re.findall(r"S1B_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}",(xml.parent/"manifest.safe").read_text("utf8")))
    name,=members
    instrument=geo.auxiliary(name)
    cal,=[r for r in instrument.iter("internalCalibrationParams") if r.findtext("swath")==swath and r.findtext("polarisation")=="VV"]
    replica,=[r for r in doc.findall(".//replicaInformation") if r.findtext("swath")==swath]
    assert replica.findtext("referenceReplica/chirpSource")=="Nominal"
    dl=[v for v in doc.findall(".//downlinkInformation") if v.findtext("swath")==swath]
    assert dl and all(abs(float(v.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))-fs)<1.e-4
        and abs(float(v.findtext("downlinkValues/pri"))-p["pri"])<1.e-12 and int(v.findtext("downlinkValues/rank"))==p["rank"] for v in dl)
    t_supp=float(instrument.findtext(".//deltaTSuppr"));bias=float(cal.findtext("swstBias"));delay=float(replica.findtext("referenceReplica/timeDelay"))
    fc=float(doc.findtext(".//radarFrequency"))
    return dict(fs=fs,carrier_hz=fc,instrument_model=name,range_decimation=dec,replica_delay_s=delay,swst_bias_s=bias,
                suppression_s=t_supp,physical_range_origin_s=p["rank"]*p["pri"]+p["swst"]+t_supp-delay-bias)


@lru_cache(maxsize=3)
def official_grid(xml):
    doc=ET.parse(xml);records=doc.findall(".//geolocationGridPoint")
    rc=np.asarray([[int(v.findtext(k)) for k in ("line","pixel")] for v in records])
    llh=np.asarray([[float(v.findtext(k)) for k in ("longitude","latitude","height")] for v in records])
    rows,cols=np.unique(rc[:,0]),np.unique(rc[:,1])
    grid=llh[np.lexsort((rc[:,1],rc[:,0]))].reshape(len(rows),len(cols),3)
    edge=np.concatenate([grid[0,:,:2],grid[1:,-1,:2],grid[-1,-2::-1,:2],grid[-2:0:-1,0,:2]])
    return doc,rc,Polygon(edge),LinearNDInterpolator(llh[:,:2],rc),RegularGridInterpolator((rows,cols),grid)


def four_points(xml,swath,area,intensity):
    doc,rc,edge,inverse,forward=official_grid(xml)
    geom=area.intersection(edge)
    if geom.is_empty or geom.area<1.e-7:return None
    border=shapely.get_coordinates(shapely.segmentize(geom.buffer(-.00002),.004))
    if not len(border):return None
    approx=inverse(border);approx=approx[np.isfinite(approx).all(axis=1)]
    if not len(approx):return None
    branch,=[r for r in doc.findall(".//swathMerge") if r.findtext("swath")==swath]
    bound,=branch.findall("swathBoundsList/swathBounds")
    opening=np.array([int(bound.findtext(k)) for k in ("firstAzimuthLine","firstRangeSample")])
    closing=np.array([int(bound.findtext(k)) for k in ("lastAzimuthLine","lastRangeSample")])
    lo=np.maximum.reduce([approx.min(axis=0)-120,rc.min(axis=0)+7,opening+5])
    hi=np.minimum.reduce([approx.max(axis=0)+120,rc.max(axis=0)-9,closing-5])
    rows,cols=[np.arange(np.ceil(a/12)*12,np.floor(b/12)*12+1,12,dtype=int) for a,b in zip(lo,hi)]
    if min(len(rows),len(cols))<2:return None
    valid=np.ones((len(rows),len(cols)),dtype=bool);values=[];xyz=[]
    shapely.prepare(area)
    url=S3+BASE+xml.parent.name+"/measurement/iw-vv.tiff"
    for dr,dc in ((-3,-3),(-3,3),(3,-3),(3,3)):
        rr,cc=np.meshgrid(rows+dr+1.5,cols+dc+1.5,indexing="ij")
        lon,lat,h=np.moveaxis(forward(np.stack((rr,cc),axis=-1)),-1,0)
        sample=intensity(url,rows+dr,cols+dc)
        valid&=shapely.contains_xy(area,lon,lat)&np.isfinite(sample)&(sample>0)
        values.append(sample)
        a,b=np.deg2rad(lon),np.deg2rad(lat)
        radius=6378137/np.sqrt(1-6.6943799901413165e-3*np.sin(b)**2)
        xyz.append(np.stack(((radius+h)*np.cos(b)*np.cos(a),(radius+h)*np.cos(b)*np.sin(a),
                             (radius*(1-6.6943799901413165e-3)+h)*np.sin(b)),axis=-1))
    return valid,np.asarray(xyz)[:,valid,:],np.mean(values,axis=0)
