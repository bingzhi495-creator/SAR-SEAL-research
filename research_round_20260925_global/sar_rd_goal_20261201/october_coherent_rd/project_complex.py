"""Reproject five short complex apertures without using ship positions or report scores."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import spearmanr
from shapely.geometry import shape

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
sys.path.insert(0,str(ROOT/"october_independent_pass"))
from map_pass import CACHE as OLD,roster,intensity,centres
from geometry import EPOCH,GPS_AT_REF,geo,read_orbit
sys.path.insert(0,str(HERE.parent/"norway_aperture_compare"))
from projector import geometry,sample_rows
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from search import ring_sum,score_grid,domain_geometry

ALL=("coherent64","coherent128","inverse128","fixed_range128","matched_power64")


def read(p):
    return json.loads(p.read_bytes())


def write(p,report):
    p.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


def group_info(g):
    g0=DATA/"october_echo_intake/private"
    src=g0 if g==1 else g0/"groups"/str(g)
    pulses=read(src/"timing.json")
    t=np.array([r["coarse_time"]+r["fine_time"]-GPS_AT_REF for r in pulses])
    assert len(t)==1410 and np.all(np.diff(t)>0)
    assert all(q["rank"]==pulses[0]["rank"] and q["swst"]==pulses[0]["swst"] for q in pulses)
    r=read(ROOT/"october_independent_pass/domain.json")
    assert g in r["groups"] and not r["uses_broadcast"]
    ori=np.load(src/f"power_{g}.npy",mmap_mode="r",allow_pickle=False)
    rc=np.load(src/"native_rc.npy",mmap_mode="r",allow_pickle=False)
    assert rc.shape==(len(t),ori.shape[-1]) and rc.dtype==np.complex64 and ori.shape[:2]==(85,64)
    pri=pulses[0]["pri"]
    starts=np.arange(len(ori))*16
    idx=np.rint((len(ori)-1)*np.arange(1,6)/6).astype(int)
    start=starts[idx]
    centered=(t[start]+t[start+63])/2
    ref=(t[starts]+t[starts+63])/2
    return pulses,t,dict(pri=pri,origin=pulses[0]["rank"]*pri+pulses[0]["swst"],
          indices=idx,starts=start,centered=centered,old_times=ref),ori,rc


def interpolation(rc,indices,r):
    k=np.floor(r).astype(int)
    f=r-k
    lo=np.clip(k,0,rc.shape[-1]-2)
    z=(1-f)*rc[indices,lo]+f*rc[indices,lo+1]
    return z,(k>=0)&(k<rc.shape[-1]-1)


def one_four_point_projection(xyz,raw_times,clock,pri,origin_range,fs,fc,orb,rc,original):
    xyz=xyz.reshape(-1,3)
    centers=clock["centered"]
    n=len(xyz)
    output=np.empty((len(ALL),n))
    counts=np.empty(n,dtype="u1")
    old=original[clock["indices"]]
    # Keep the acquisition-time wrap and physical range model identical to the power reference.
    for off in range(0,n,384):
        tr=slice(off,min(off+384,n))
        points=xyz[tr]
        a,f=geometry(points,centers,clock["origin"],orb,fc)
        center_r=(a-origin_range)*fs
        ok=(center_r>=0)&(center_r<rc.shape[1]-1)
        rows=[]
        for j,start in enumerate(clock["starts"]):
            ii=np.arange(start-32,start+96)
            dt=raw_times[ii]
            tau,_=geometry(points,dt,clock["origin"],orb,fc)
            loc=(tau-origin_range)*fs
            actual,supported=interpolation(rc,ii,loc)
            fixed,same=interpolation(rc,ii,center_r[:,j,None])
            ok[:,j]&=supported.all(axis=1)&same.all(axis=1)
            p=np.exp(2j*np.pi*fc*(tau-a[:,j,None]))
            tape_a=np.hanning(64)
            tape_b=np.hanning(128)
            def window(z,w):
                return np.abs(z@w)**2/np.dot(w,w)
            rows.append(np.stack((window((actual*p)[:,32:96],tape_a),
                                 window(actual*p,tape_b),
                                 window(actual*p.conj(),tape_b),
                                 window(fixed*p,tape_b))))
        values=np.stack(rows,axis=2)
        denom=np.maximum(ok.sum(1),1)
        output[:4,tr]=np.sum(values*ok,axis=2)/denom
        output[4,tr]=sample_rows(old,f,center_r,ok,pri)
        counts[tr]=ok.sum(1)
    return output.reshape(len(ALL),4,-1).mean(axis=1),counts.reshape(4,-1).min(axis=0)


def scan(g):
    packets,t,clock,old,rc=group_info(g)
    roster_,ocean=roster()
    footprint=shape(roster_[g]["geometry"])
    sea=footprint.intersection(ocean)
    orb=read_orbit(OLD/(OLD/"orbit_name.txt").read_text().strip())
    r=read(ROOT/"october_independent_pass/product_xml.json")["sources"]
    new=DATA/HERE.name/"private"/str(g);new.mkdir(exist_ok=True,parents=True)
    report={}
    inputs={}
    for row in [z for z in r if z["member"]=="annotation/iw-vv.xml"]:
        name=row["product"]
        xml=OLD/"official_xml"/name/"annotation_vv.xml"
        assert sha256(xml.read_bytes()).hexdigest()==row["sha256"]
        url=f"https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/{name}/measurement/iw-vv.tiff"
        geo_grid=centres(xml,footprint,sea,12,measurement_url=url,intensity_reader=intensity)
        suffix=name[-4:]
        if geo_grid is None:continue
        valid,xyz,focused,_=geo_grid
        if not valid.any():continue
        params=geo(packets,xml,xml.parent/"manifest.safe")
        previous=OLD/str(g)/f"sea_{suffix}.npz"
        with np.load(previous,allow_pickle=False) as arr:
            original_map=arr["power"];xy_saved=arr["xy"];mask=arr["mask"]
            assert np.all(~mask|valid)
            assert np.array_equal(focused[mask],arr["reference"][mask])
        xyz=xyz[:,mask[valid]]
        # Match the inherited range support and background-ring exposure before inspecting reports.
        values,look=one_four_point_projection(xyz,t,clock,clock["pri"],params["physical_range_origin_s"],
                                              params["fs"],params["carrier_hz"],orb,rc,old)
        combined=(look==len(clock["indices"]))&np.isfinite(values).all(0)&(values>0).all(0)
        rd_mask=np.zeros(mask.shape,bool);rd_mask[mask]=combined
        use=rd_mask.copy()
        full=np.full((*mask.shape,2),np.nan);full[mask]=xy_saved
        count=ring_sum(use.astype("i4"))
        core=nd_eroded(use)&(count>=100)
        old_core=nd_eroded(mask)&(ring_sum(mask.astype("i4"))>=100)
        area,native=domain_geometry(full,core)
        sources={"original_85":np.where(use,original_map,np.nan),"focused":np.where(use,focused,np.nan)}
        for k,v in zip(ALL,values):
            out=np.full(mask.shape,np.nan);out[mask]=np.where(combined,v,np.nan);sources[k]=out
        qc={}
        target=score_grid(sources["focused"],use,core,count)[core]
        if len(target):
            for k,value in sources.items():
                if k=="focused":continue
                powers=value[core]
                lhs=score_grid(value,use,core,count)[core]
                assert np.isfinite(lhs).all()
                qc[k]=dict(intensity=float(spearmanr(powers,focused[core]).statistic),
                           local_contrast=float(spearmanr(lhs,target).statistic))
        stem=new/f"fields_{suffix}.npz"
        np.savez_compressed(stem,mask=use,core=core,xy=full[use],**sources)
        report[suffix]=dict(old_valid=int(mask.sum()),common=int(use.sum()),old_core=int(old_core.sum()),
             core=int(core.sum()),area_km2=area.area/1e6,mean_area_per_cell_m2=float(native/max(core.sum(),1)),correlation=qc)
    assert report
    write(HERE/f"group_{g}.json",dict(group=g,images=report,fixed_indices=clock["indices"].tolist(),
         used_positions=False,recorded_pulses=len(t),coherence_lengths=[64,128],gps_epoch_offset_seconds=GPS_AT_REF))
    print(g,{s:(v["common"],v["core"]) for s,v in report.items()},flush=True)


def nd_eroded(a):
    from scipy.ndimage import binary_erosion
    return binary_erosion(a,structure=np.ones((3,3),bool))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("group",type=int);scan(p.parse_args().group)
