"""Measure a common short-window power response at four previously admitted historical civil references.

Use their existing focused-time positions and first eligible raw burst. Freeze every
geometry window, required baseline-chunk size and common budget before looking at echo.
One 96-pulse Hann aperture per raw group is shared among that group's admitted subjects.
Use swath-specific AUX_INS steering and fixed-ground Doppler; the comparator branches
reverse the frequency sign or average all its bins. Report anonymised aggregates only.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.signal import fftconvolve
from shapely.geometry import shape, Point
import shapely
import zstandard

from partial_static_rd import BASE, C, CAP, DAY, HERE, NFFT, TREE, coordinates, get, orbital
from partial_static_rd import packet_time, packets, read, site_grid, summary


def source_assignments(cache, water, features, ll, times):
    from finland import at, epoch, load_day
    clocks,categories,_=load_day(cache)
    reports=clocks["receiver"]
    admitted={}
    for f in sorted(features, key=lambda s:s["properties"]["index"]):
        h=f["properties"]
        mid=(epoch(h["first_measured_utc"])+epoch(h["last_estimated_utc"]))/2
        domain=shape(f["geometry"]).intersection(water)
        for ident,point in at(reports,mid,30).items():
            if ident in categories and ident not in admitted and domain.covers(Point(point)):
                admitted[ident]=h["index"]
    assert len(admitted)==len(ll)
    assignment=[]
    for pt,ts in zip(ll,times):
        pos=at({i:reports[i] for i in admitted},ts,30)
        matches=[i for i,xy in pos.items() if np.allclose(pt,xy,rtol=0,atol=1e-8)]
        assert len(matches)==1
        assignment.append(admitted[matches[0]])
    return np.asarray(assignment)


def prefix(meta,group):
    b=(meta/f"prefix{group}.bin").read_bytes().decode()
    p=json.JSONDecoder().raw_decode(b,b.index("{",b.index("[",b.index('"metadata"'))))[0]
    array=read(meta/f"shape{group}.json")
    assert array["data_type"]=="complex64" and [q["name"] for q in array["codecs"]]==["bytes","zstd"]
    assert array["codecs"][0]["configuration"]["endian"]=="little"
    return p,array["shape"],array["chunk_grid"]["configuration"]["chunk_shape"]


def swath_geometry(xml,p):
    doc=ET.parse(xml)
    assert doc.findtext(".//adsHeader/absoluteOrbitNumber")=="28813" and doc.findtext(".//adsHeader/polarisation")=="VV"
    assert hashlib.sha256(xml.read_bytes()).hexdigest()==read(xml.parent/"annotation_vv.xml.json")["sha256"]
    sw="IW"+str(p["swath_number"]-9)
    down,=[x for x in doc.findall(".//downlinkInformation") if x.findtext("swath")==sw]
    fs=float(down.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))
    assert p["rank"]==int(down.findtext("downlinkValues/rank")) and abs(p["pri"]-float(down.findtext("downlinkValues/pri")))<1e-12
    aux_name,=set(re.findall(r"S1B_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}",(xml.parent/"manifest.safe").read_text(encoding="utf8")))
    aux=ET.parse(xml.parents[2]/(aux_name+"_instrument.xml"))
    item,=[v for v in aux.iter("swathParams") if v.findtext("swath")==sw]
    rate=float(item.findtext("radarParams/azimuthSteeringRate"))
    cal,=[v for v in aux.iter("internalCalibrationParams") if v.findtext("swath")==sw and v.findtext("polarisation")=="VV"]
    rep,=[v for v in doc.findall(".//replicaInformation") if v.findtext("swath")==sw]
    assert rep.findtext("referenceReplica/chirpSource")=="Nominal"
    dt=p["rank"]*p["pri"]+p["swst"]
    origin=dt+float(aux.findtext(".//deltaTSuppr"))-float(rep.findtext("referenceReplica/timeDelay"))-float(cal.findtext("swstBias"))
    return fs,origin,float(doc.findtext(".//radarFrequency")),rate,dt


def prepare(project,data,independent=False,committed=frozenset()):
    from pyproj import Transformer
    from finland import PRODUCT
    from screen import masks
    from focused_fixed import footprint_inverse
    cache=data/HERE.name
    root=cache/"partial_civilian_rd";root.mkdir(exist_ok=True)
    parent=data/"finnish_independent_sea"
    private=parent/"private";meta=parent/"metadata"/PRODUCT
    source=np.load(cache/"declared_civilian_focused_VV.npz",allow_pickle=False)
    # Read the prior coordinates/clock here. The stored focused power is opened at scoring only.
    ll,times=source["ll"],source["epoch"]
    assert ll.shape==(4,2) and read(HERE/"focused_civilian.json")["validated_focused_windows"]==len(times)
    water=masks(cache,data)["FIN"]
    features=read(cache/"matched.geojson")["features"]
    groups=source_assignments(cache,water,features,ll,times)
    folder={v["properties"]["index"]:v for v in features}
    orb=orbital(next(private.glob("S1B_OPER_AUX_POEORB*.EOF")))
    ecef=Transformer.from_crs(4979,4978,always_xy=True)
    xmls=sorted((private/"official_xml").glob("*/annotation_vv.xml"))
    all_masks={}; entries={}; infos=[]; excluded=Counter()
    jobs=[]
    for g in sorted(set(groups.tolist())):
        members=np.flatnonzero(groups==g)
        if independent and len(members)>1:
            jobs.extend((g,np.array([j])) for j in members)
        else:
            jobs.append((g,members))
    for g,idx in jobs:
        dest=root/str(g);dest.mkdir(exist_ok=True)
        p,(nr,nc),(h,w)=prefix(meta,g)
        fs_list=[];origin_list=[];xyz=[];water_list=[];angular=[]
        pp=shape(folder[g]["geometry"]).intersection(water)
        for j in idx:
            coords=ll[j:j+1]
            xml=max(xmls,key=lambda path:float(footprint_inverse(path,coords)[1][0]))
            llh,_,_=site_grid(xml,coords,footprint_inverse);llh=llh[0]
            freqs=swath_geometry(xml,p);fs_list.append(freqs[0]);origin_list.append(freqs[1]);angular.append(freqs[3])
            fc,dt=freqs[2],freqs[4]
            xyz.append(np.stack(ecef.transform(*np.moveaxis(llh,-1,0)),axis=-1))
            water_list.append(shapely.intersects_xy(pp,llh[:,:,0],llh[:,:,1]))
        xyz=np.array(xyz); water_list=np.array(water_list)
        fs,steer=fs_list[0],angular[0]
        assert len(set(fs_list))==len(set(angular))==1
        origin=np.asarray(origin_list)[:,None,None]
        n=round(fs*p["tx_pulse_length"])
        pri=p["pri"];t0=packet_time(p)
        nominal=Counter(v["properties"]["pulses"] for v in features
                        if v["properties"]["swath"]==folder[g]["properties"]["swath"]).most_common(1)[0][0]
        missing=nominal-nr
        if missing:
            assert g==0 and missing>0
            # The initial group contains the tail. Check its missing prefix duration against the same
            # swath's measured first-pulse times in the following two successive full groups.
            f1,sh1,_=prefix(meta,g+3);f2,sh2,_=prefix(meta,g+6)
            assert sh1[0]==sh2[0]==nominal and p["swath_number"]==f1["swath_number"]==f2["swath_number"]
            expected=2*packet_time(f1)-packet_time(f2)
            assert abs(t0-expected-missing*pri)<1.e-4
        mid=t0+(.5*(nominal-1)-missing)*pri
        ksteer=2*fc/C*np.linalg.norm(orb(mid,1))*np.deg2rad(steer)
        def mismatch(start):
            t=t0+(start+(NFFT-1)/2)*pri
            fd=coordinates(xyz[:,7,7,:],t,orb,dt,fs,0.,fc)[1]
            return float(np.median(abs(fd-ksteer*(t-mid))))
        starts=range(0,nr-NFFT+1,h)
        start=min(starts,key=mismatch)
        url=BASE+PRODUCT+f"/burst_{g}/"
        selected=packets(url,dest,start+NFFT)[start:]
        keys=("swath_number","range_decimation","rank","swst","pri","tx_pulse_start_freq","tx_ramp_rate","tx_pulse_length")
        assert len(selected)==NFFT and all(all(v[k]==p[k] for k in keys) and v["sync_marker_valid"]
                and not v["error_flag"] and v["signal_type_name"]=="echo" for v in selected)
        ts=np.array([packet_time(v) for v in selected]);assert np.all(np.diff([v["pri_count"] for v in selected])==1)
        assert np.max(abs(np.diff(ts)-pri))<2.e-5
        t=(ts[-1]+ts[0])/2;col,fd=coordinates(xyz,t,orb,dt,fs,origin,fc)
        rows=list(range(start//h,(start+NFFT-1)//h+1))
        for i in rows:
            tree=json.loads(get(TREE+PRODUCT+f"/burst_{g}/echo/c/{i}?recursive=false&limit=100",dest/f"tree_{i}.json"))
            for v in tree:
                if v["type"]=="file":
                    entries[g,i,int(v["path"].split("/")[-1])]=int(v["size"])
        info=dict(group=g,swath=folder[g]["properties"]["swath"],references=len(idx),source_pulses=nr,
                  partial_source_group=bool(missing),aperture_pulses=NFFT,aperture_ms=float(1000*(ts[-1]-ts[0])),
                  frequency_spacing_Hz=1/(NFFT*pri),hard_geometry_steering_deg_per_s=steer,
                  median_approximate_boresight_frequency_mismatch_Hz=mismatch(start))
        infos.append(info)
        for q,j in enumerate(idx):
            if not np.all((col[q]>=0)&(col[q]<nc-n)):
                excluded["incomplete_fast_time_support"]+=1;continue
            y,x=np.mgrid[-7:8,-7:8]
            if not water_list[q,7,7] or np.sum(((x*x+y*y>=16)&(x*x+y*y<=49))&water_list[q])<12:
                excluded["nominal_water_support"]+=1;continue
            left=int(np.floor(col[q].min()))//w;right=(int(np.floor(col[q].max()))+n)//w
            assert right*w<nc
            all_masks[int(j)]=dict(keys=[(g,a,b) for a in rows for b in range(left,right+1)],g=g,n=n,
                col=col[q]-left*w,fd=fd[q],water=water_list[q],pri=pri,p=p,fs=fs,
                w=w,h=h,start=start,rows=rows,left=left,right=right,url=url,dest=dest)
    used=set();selected={}
    for j,m in sorted(all_masks.items(),key=lambda p:(p[1]["g"],p[0])):
        extra=set(m["keys"])-used
        if sum(entries[k] for k in used|extra|committed)>CAP:
            excluded["predeclared_budget"]+=1
        else:
            selected[j]=m;used.update(extra)
    assert len(selected)+sum(excluded.values())==len(ll)
    plan=dict(protocol="Original historical civil contact roster and oldest qualifying burst, original focused-time chart/lattice, one geometry-only common 96-pulse Hann window per burst, no retraining or peak-based repositioning. Full fast-time support and 12 MB additional baseline echo cap.",
        control="Signed Doppler from fixed-ground orbit geometry, opposite sign and frequency mean on identical native power; no motion compensation. All geometry and bytes locked for every subject before any new echo chunk is opened.",
        reference_sources=["https://www.digitraffic.fi/en/marine-traffic/","https://sentiwiki.copernicus.eu/web/s1-processing"],
        admitted_references=len(ll),selected=len(selected),excluded=dict(excluded),groups=infos,
        complete_windows_by_group={str(g):sum(q["g"]==g for q in selected.values()) for g in sorted(set(groups.tolist()))},
        tiles=len(used),echo_bytes=sum(entries[k] for k in used),hard_cap_bytes=CAP,
        temporal_support_note="For the partial first burst, reconstruct the nominal midpoint from measured same-swath successors and missing pulse count, checked within 100 us; evaluate only retained measured pulses.",
        new_truth_boxes=0,search_area_km2=None,detection_precision=None)
    if independent:
        plan["protocol"]="Before reviewing new RD intensities, the common-window geometry revealed a high groupwise mismatch for the two subjects in the same burst. Retain the common-aperture primary and also evaluate a 96-pulse aperture selected separately per subject by the same geometry-only rule, same group, ground center, mask, and full-range support."
        plan["unique_combined_echo_bytes"]=sum(entries[k] for k in used|committed)
    digest=json.dumps(plan,indent=2,allow_nan=False).encode()
    lock=root/("plan_independent.json" if independent else "plan.json")
    if lock.exists():
        assert lock.read_bytes()==digest, "Geometry or budget changed since locking"
    else:
        lock.write_bytes(digest)
    return plan,selected,entries,source


def measure(m,sizes):
    chunks=[]
    for i in m["rows"]:
        columns=[]
        for k in range(m["left"],m["right"]+1):
            raw=get(m["url"]+f"echo/c/{i}/{k}",m["dest"]/f"raw_{i}_{k}.zst",size=sizes[m["g"],i,k])
            b=zstandard.ZstdDecompressor().decompress(raw,max_output_size=m["h"]*m["w"]*8)
            columns.append(np.frombuffer(b,dtype="<c8").reshape(m["h"],m["w"]))
        chunks.append(np.concatenate(columns,axis=1))
    raw=np.concatenate(chunks,axis=0)[:NFFT]
    assert raw.shape[0]==NFFT and np.isfinite(raw).all() and raw.imag.any() and raw.real.any()
    p=m["p"];t=np.arange(m["n"])/m["fs"]
    chirp=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t)).astype("c8")
    rc=fftconvolve(raw,chirp[::-1].conj()[None,:],mode="valid",axes=1)/np.linalg.norm(chirp)
    j=rc.shape[1]//2
    err=abs(np.vdot(chirp.astype("c16"),raw[48,j:j+len(chirp)].astype("c16"))/np.linalg.norm(chirp)-rc[48,j])/np.max(abs(rc))
    assert err<1.e-5
    w=np.hanning(NFFT)[:,None];amp=rc*w
    pow=abs(np.fft.fftshift(np.fft.fft(amp,axis=0),axes=0))**2/np.sum(w**2)
    pv=abs(pow.sum()*np.sum(w**2)/NFFT-np.sum(abs(amp)**2))/np.sum(abs(amp)**2)
    assert pv<1.e-9
    ix=m["col"].astype(int);frac=m["col"]-ix
    assert ix.min()>=0 and ix.max()<pow.shape[1]-1
    def sample(f):
        fx=f*m["pri"]*NFFT+NFFT//2;low=np.floor(fx).astype(int);a=fx-low
        def at(x):
            return (1-a)*pow[low%NFFT,x]+a*pow[(low+1)%NFFT,x]
        return (1-frac)*at(ix)+frac*at(ix+1)
    mean=pow.mean(0)
    dft_errors=[]
    for shift in (-23,0,37):
        col=int(ix[7,7])
        expected=abs(np.sum(amp[:,col]*np.exp(-2j*np.pi*shift*np.arange(NFFT)/NFFT)))**2/np.sum(w**2)
        actual=pow[(shift+NFFT//2)%NFFT,col]
        dft_errors.append(abs(actual-expected)/max(expected,1e-16))
    assert max(dft_errors)<1e-9
    return (sample(m["fd"]),sample(-m["fd"]),(1-frac)*mean[ix]+frac*mean[ix+1]),float(err),float(pv),float(max(dft_errors))


def evaluate(plan,windows,sizes,source):
    signals=[];water=[];errs=[]
    for j,m in windows.items():
        rows,err,pv,dft=measure(m,sizes)
        signals.append([*rows,source["power"][j]])
        water.append(m["water"]);errs.append([err,pv,dft])
    if signals:
        stats={};whole_ring={};ctr=[]
        for field,k in zip(np.moveaxis(np.asarray(signals),1,0),
            ("geometric_signed","opposite_sign","frequency_mean","same_lattice_focused_VV")):
            assert np.all(np.isfinite(field)) and field.min()>0
            stats[k],c=summary(field,np.asarray(water));ctr.append(c)
            whole_ring[k],_=summary(field,np.ones_like(water,dtype=bool))
        if len(windows)==4:
            prior=read(HERE/"focused_civilian.json")
            old=prior["center_single_vs_local_median"]["min_median_max_dB"][1]
            assert abs(whole_ring["same_lattice_focused_VV"]["center"]["median_dB"]-old)<1e-9
        y,x=np.mgrid[-7:8,-7:8];rings=((x*x+y*y>=16)&(x*x+y*y<=49))[None]&np.asarray(water)
        plan.update(central_contrast=stats,ring_samples_per_site_minmax=[int(rings.sum((1,2)).min()),int(rings.sum((1,2)).max())],
            signed_center_contrast_higher_than_opposite=int((ctr[0]>ctr[1]).sum()),
            matched_filter_max_relative_error=float(np.max(errs,axis=0)[0]),parseval_max_relative_error=float(np.max(errs,axis=0)[1]),
            direct_complex_dft_max_relative_error=float(np.max(errs,axis=0)[2]),
            original_unmasked_full_ring_diagnostic=whole_ring,
            ring_interpretation="The primary background is clipped to charted Finnish water and the first qualifying SLC burst footprint. The original focused-only comparison uses the entire 104-cell ring; its median is reproduced as a separate, potentially land-contaminated diagnostic.")
    plan["scope"]="Historical reported presence near a static-geometry projected cell. Echo ambiguities, motion-induced displacement, intensity from surrounding terrain or unknown objects, and the positive selection bias of a central maximum remain. The four contacts do not identify native RD pixels, supply masks, or establish detection accuracy."
    return plan


def main(project,data):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    primary=prepare(project,data)
    committed=set(k for window in primary[1].values() for k in window["keys"])
    alternate=prepare(project,data,True,committed)
    report=evaluate(*primary)
    sensitivity=evaluate(*alternate)
    sensitivity["geometry_mismatch_by_group"]={
        str(g): dict(n=len(values),min_median_max_Hz=[float(q) for q in np.percentile(values,[0,50,100])])
        for g in sorted(set(q["group"] for q in sensitivity["groups"]))
        for values in [[q["median_approximate_boresight_frequency_mismatch_Hz"] for q in sensitivity["groups"] if q["group"]==g]]
    }
    del sensitivity["groups"]
    report["individually_timed_geometry_sensitivity"]=sensitivity
    (HERE/"partial_civilian_rd.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)

