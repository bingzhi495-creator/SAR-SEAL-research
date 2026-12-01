"""Check archived RF samples behind mapped wake-label pixels, without vessel reports or detector output."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.fft import fft, fftshift
import shapely
from shapely.geometry import box, shape, Polygon
from shapely.ops import unary_union
import tifffile

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path[:0]=[str(STUDY/"channel_independent_sources"),str(STUDY/"range_grid_validation"),str(STUDY/"tools_local")]
from archives import Directory, zen_record, write_atomic
from wakes import SELECTED
from acquire import PRIVATE
from range_support import prescription
from validate_grid import C, GPS_AT_REF, precise_orbit, sec
from pyproj import Geod, Transformer

GEOD=Geod(ellps="WGS84")
GROUPS=range(7,35,3)

def radar_data():
    here=STUDY/"denmark_iw3_repeat"
    features=json.loads((STUDY/"public_segment_geometry/private/matched_bursts.geojson").read_bytes())["features"]
    data={}
    spectral_error=[]
    clock_error=[]
    catalogue_time_overlap=[]
    durations=[]
    nominal_overlap_seconds=[]
    for index in GROUPS:
        asset=here/"private"/str(index)
        packets=json.loads((asset/"timing.json").read_bytes())
        echo=np.load(asset/"native_rc.npy",mmap_mode="r",allow_pickle=False)
        power=np.load(asset/f"power_{index}.npy",mmap_mode="r",allow_pickle=False)
        clocks=json.loads((asset/f"power_clock_{index}.json").read_bytes())
        headers=np.array([p["coarse_time"]+p["fine_time"]-GPS_AT_REF for p in packets])
        pri=packets[0]["pri"]
        assert len(packets)==1410 and echo.shape==(1410,17218) and power.shape==(85,64,17218)
        assert all(p["swath_number"]==12 and p["samples_per_line"]==19722 for p in packets)
        assert .9*pri<np.diff(headers).min() and np.diff(headers).max()<1.1*pri
        starts=np.arange(85)*16
        t=.5*(headers[starts]+headers[starts+63])
        clock_error.append(np.max(abs(t-np.asarray(clocks["centres_s"]))))
        f=features[index]
        props=f["properties"]
        assert props["swath"]=="IW3" and props["index"]==index
        assert max(abs(headers[0]-sec(props["raw_start"])),abs(headers[-1]-sec(props["raw_end"])))<1e-5
        catalogue_time_overlap.append(props["intersection_fraction_of_raw"])
        durations.append(headers[-1]-headers[0])
        nominal_overlap_seconds.append(durations[-1]*props["intersection_fraction_of_raw"])
        # Check frequencies and range across the band against actual complex samples.
        taper=np.hanning(64).astype(np.float32)
        norm=np.sum(taper.astype(float)**2)
        columns=np.arange(8)*((echo.shape[1]-1)//7)
        for j in (0,42,84):
            a=np.asarray(echo[starts[j]:starts[j]+64])[:,columns]
            f64=fftshift(fft(a*taper[:,None],axis=0),axes=0)
            calculated=(f64.real**2+f64.imag**2)/norm
            stored=np.asarray(power[j])[:,columns]
            spectral_error.append(np.max(abs(calculated-stored))/np.max(stored))
        poly=shape(f["geometry"])
        shapely.prepare(poly)
        data[index]=dict(foot=poly,power=power,packets=packets,t=t,rank_swst=clocks["rank_swst_s"],pri=pri)
    assert max(spectral_error)<1e-5 and max(clock_error)<1e-6
    return data,dict(groups=len(data),raw_pulses_per_group=1410,native_valid_fast_time_samples=17218,
                     raw_fast_time_samples=19722,rd_windows_per_group=85,doppler_cells=64,trailing_unwindowed_pulses=2,
                     independently_recomputed_spectral_values=len(spectral_error)*64*len(columns),
                     max_peak_normalized_spectral_error=float(max(spectral_error)),
                     per_burst_first_to_last_packet_s=[float(min(durations)),float(max(durations))],
                     per_burst_actual_and_official_overlap_s=[float(min(nominal_overlap_seconds)),float(max(nominal_overlap_seconds))],
                     max_reconstructed_window_centre_error_s=float(max(clock_error)),
                     min_fraction_raw_interval_intersecting_official_burst=float(min(catalogue_time_overlap)))

def source_geometry(cache):
    archive=Directory(cache,zen_record(cache,18391027),"UEIKAP_SAR.zip")
    pairs=defaultdict(dict)
    for f in archive.files:
        if not any(date in f.filename for date in SELECTED):continue
        layer=next((k for k in ("images_tifs","labels_jsons") if "/"+k+"/" in f.filename),None)
        if layer:
            # Image-scene, subscene and crop suffice; do not read the rest of the name as a ship key.
            key=re.search(r"(S1[ABC])_(\d{8}T\d{6})_TC_?sub(\d+)_crop(\d+)",Path(f.filename).name,re.I).groups()
            assert layer not in pairs[key]
            pairs[key][layer]=f
    assert len(pairs)==20 and all(len(v)==2 for v in pairs.values())
    results=[]
    for key,p in sorted(pairs.items()):
        with tifffile.TiffFile(BytesIO(archive.member(p["images_tifs"]))) as tf:
            page=tf.pages[0]
            assert page.shape==(512,512,3)
            dx,dy,_=page.tags[33550].value
            _,_,_,x0,y0,_=page.tags[33922].value
        ann=json.loads(archive.member(p["labels_jsons"]))
        assert {c["name"] for c in ann["categories"]}=={"wake"}
        polys=[]
        for obj in ann["annotations"]:
            for seg in obj["segmentation"]:
                v=np.asarray(seg).reshape(-1,2)
                polys.append(shapely.make_valid(Polygon(np.c_[x0+dx*v[:,0],y0-dy*v[:,1]])))
        results.append((key[1],x0,y0,dx,dy,unary_union(polys)))
    return results

def grd_models():
    out={}
    for date in SELECTED:
        path,=PRIVATE.glob("S1A_IW_GRDH_1SDV_"+date+"_*.xml")
        root=ET.parse(path)
        ties=root.findall(".//geolocationGridPoint")
        xyz=np.array([[float(v.findtext(k)) for k in ("longitude","latitude","height")] for v in ties])
        out[date]=(root,LinearNDInterpolator(xyz[:,:2],xyz[:,2]))
    return out

def window_support(xyz,record,rule,carrier,orbit):
    t=record["t"]
    rank=record["rank_swst"]
    transmit=orbit(t-rank)
    velocities=orbit(t-rank,1)
    receive=orbit(t)
    receive_v=orbit(t,1)
    w=np.arange(len(t))
    power=record["power"]
    support=np.zeros(len(xyz),dtype=int)
    for start in range(0,len(xyz),256):
        q=xyz[start:start+256]
        a=transmit-q[:,None,:]
        rt=np.linalg.norm(a,axis=-1)
        ar=receive+receive_v*(2*rt/C-rank)[:,:,None]-q[:,None,:]
        rr=np.linalg.norm(ar,axis=-1)
        r=( (rt+rr)/C-rule["origins"]["physical_nominal"])*rule["fs"]
        f=-carrier/C*(np.einsum("ijk,jk->ij",a,velocities)/rt+np.einsum("ijk,jk->ij",ar,receive_v)/rr)
        left=np.floor(r).astype(int)
        valid=(left>=0)&(left+1<power.shape[2])
        left=np.clip(left,0,power.shape[2]-2)
        freq=np.floor(f*record["pri"]*64+32).astype(int)
        # A valid bilinear estimate requires the four actual stored samples.
        for df in (0,1):
            for dr in (0,1):
                sample=power[w,(freq+df)%64,left+dr]
                valid &= np.isfinite(sample)&(sample>=0)
        support[start:start+len(q)]=valid.sum(axis=1)
    return support

def measure(chips,radar,grd,step):
    orbit=precise_orbit()
    ecef=Transformer.from_crs(4979,4978,always_xy=True)
    grid=np.arange(step/2,512,step)
    items=[]
    for date,x0,y0,dx,dy,wake in chips:
        seqx,seqy=x0+grid*dx,y0-grid*dy
        x,y=np.meshgrid(seqx,seqy)
        areas=[]
        for lat in seqy:
            xx=x0+np.array([0,step,step,0])*dx
            yy=lat+np.array([-.5,-.5,.5,.5])*step*dy
            areas.append(abs(GEOD.polygon_area_perimeter(xx,yy)[0]))
        areas=np.broadcast_to(np.asarray(areas)[:,None],x.shape)
        nominal=np.zeros(x.shape,dtype=bool)
        measured=np.zeros(x.shape,dtype=int)
        frame=box(x0,y0-512*dy,x0+512*dx,y0)
        xml,itp=grd[date]
        carrier=float(xml.findtext(".//radarFrequency"))
        for index,d in radar.items():
            if not frame.intersects(d["foot"]):continue
            choose=shapely.intersects_xy(d["foot"],x,y)
            if not choose.any():continue
            nominal |= choose
            h=itp(x[choose],y[choose])
            assert np.isfinite(h).all()
            xyz=np.stack(ecef.transform(x[choose],y[choose],h),axis=1)
            rule=prescription(index,xml,d["packets"])
            assert rule["n"]==d["power"].shape[2]
            measured[choose]=np.maximum(measured[choose],window_support(xyz,d,rule,carrier,orbit))
        label=shapely.intersects_xy(wake,x,y)
        record={}
        for key,mask in [("nominal_burst_geometry",nominal),("at_least_one_measured_window",measured>0),
                         ("all_85_measured_windows",measured==85)]:
            record[key]=(int(mask.sum()),int((mask&label).sum()),float(areas[mask].sum()/1e6),
                         float(areas[mask&label].sum()/1e6))
        items.append(record)
    out={}
    for key in items[0]:
        scores=[v[key] for v in items]
        out[key]=dict(chips_with_supported_centres=sum(x[0]>0 for x in scores),
                      wake_files_with_supported_centres=sum(x[1]>0 for x in scores),
                      supported_chip_cells=sum(x[0] for x in scores),supported_wake_cells=sum(x[1] for x in scores),
                      supported_chip_area_sum_km2=sum(x[2] for x in scores),supported_wake_area_sum_km2=sum(x[3] for x in scores))
    return dict(chips=len(chips),lattice_side=len(grid),native_geotiff_pixel_step=step,fill_method="fixed cell centers and WGS84 geodesic cell areas",support=out)

def main(cache,out):
    radar,qa=radar_data()
    chips=source_geometry(cache)
    grd=grd_models()
    results={str(step):measure(chips,radar,grd,step) for step in (8,4)}
    report=dict(instrument_qa=qa,source_chips_tested=len(chips),source_AIS_rows_read=0,
               positive_reference_geometry="published wake polygons",fixed_chip_lattices=results,
               fixed_band="all native IW3 valid range columns, all 85 available 64-pulse windows",
               actual_signal_evidence="four finite nonnegative neighboring RD powers per corresponding range/Doppler/window",
               azimuth_support="official paired focused-burst footprint plus measured, packet-timed aperture; not an individual scatterer's origin",
               registered_hull_masks=False,scored_detection=False,new_acquisitions=0)
    write_atomic(out/"coverage.json",(json.dumps(report,indent=2)+"\n").encode())

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();main(a.source_cache.resolve(),a.output.resolve())
