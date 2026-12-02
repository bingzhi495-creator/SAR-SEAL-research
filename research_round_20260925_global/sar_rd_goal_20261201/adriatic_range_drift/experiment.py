"""Determine whether an IW2 drift learned on separate times and ranges transfers."""
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import zstandard

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"adriatic_beam_check"))
from beam import EARLIER,DEST,PRODUCT,WORK,circular,read,write
from admit import instrument


def packets(group):
    data=[]
    dirs=[EARLIER/f"ordinary_{group}",DEST/str(group)]
    for ix in range(32):
        path=next((d/f"packet_{ix}.bin" for d in dirs if (d/f"packet_{ix}.bin").is_file()),None)
        if path is None:
            break
        data.append(path.read_bytes())
    raw=b"".join(data).decode("utf8")
    i=raw.index("[",raw.index('"metadata"'))+1
    dec=json.JSONDecoder();records=[]
    while i<len(raw):
        while i<len(raw) and raw[i] in " ,\n\r\t":i+=1
        try:
            r,i=dec.raw_decode(raw,i)
        except json.JSONDecodeError:
            break
        records.append(r)
        if raw[i:].lstrip().startswith("]"):
            break
    return records


def observe(group,r,c,h,w,prf):
    name=f"ordinary_{r}_{c}.zst"
    choices=[d/name for d in (EARLIER/f"ordinary_{group}",DEST/str(group)) if (d/name).is_file()]
    assert len(choices)==1
    raw=choices[0].read_bytes()
    z=zstandard.ZstdDecompressor().decompress(raw,max_output_size=h*w*8)
    x=np.frombuffer(z,"<c8").reshape(h,w)[:64].astype(np.complex128)
    win=np.hanning(64)
    prod=((win[1:]*win[:-1])[:,None]*x[:-1].conj()*x[1:]).sum(0)
    values=np.angle([prod.sum()]+[a.sum() for a in np.array_split(prod,4)])*prf/(2*np.pi)
    return values


def corrected(ttrain,vals,stest,tvalid,observed,prf):
    residual=circular(vals-stest*ttrain,prf)
    origin=np.angle(np.mean(np.exp(2j*np.pi*residual/prf)))*prf/(2*np.pi)
    centered=circular(residual-origin,prf)
    permitted=np.max(abs(centered))<.35*prf
    y=origin+centered
    intercept=float(np.mean(y))
    benchmark=stest*tvalid
    arms=dict(official=benchmark,intercept_only=benchmark+intercept)
    slope=bias=None
    if permitted:
        slope,bias=np.polyfit(ttrain,y,1)
        shuffled=np.polyfit(ttrain,np.roll(y,4),1)
        slope0=float(ttrain@y/(ttrain@ttrain))
        arms.update(slope_only=benchmark+slope0*tvalid,relative_line=benchmark+bias+slope*tvalid,
                    shifted_training=benchmark+np.polyval(shuffled,tvalid))
    original=abs(circular(observed-benchmark,prf))
    out={}
    for k,pred in arms.items():
        err=abs(circular(observed-pred,prf))
        assert max(abs(abs(circular(observed-(pred+prf),prf))-err))<1e-8
        assert max(abs(abs(circular(observed-(pred-prf),prf))-err))<1e-8
        out[k]=dict(median_abs_Hz=float(np.median(err)),mean_abs_Hz=float(np.mean(err)),
                  improved_over_official=int(sum(err<original-1e-9)))
    return dict(train_max_residual_from_circular_center_PRF=float(max(abs(centered))/prf),
               linear_fit_admitted=bool(permitted),correction_slope_Hz_s=None if slope is None else float(slope),
               correction_intercept_Hz=None if bias is None else float(bias),
               test=out)


def main():
    prior=read(HERE.parent/"adriatic_beam_check/dense_scan.json")
    registry=read(HERE.parent/"adriatic_static_geometry/auxiliary.json")
    s,=[r for r in prior["results"] if r["swath"]=="IW2"]
    group,=[int(d.name.split("_")[-1]) for d in EARLIER.glob("ordinary_*")
            if json.JSONDecoder().raw_decode((d/"packet_0.bin").read_text(encoding="utf8").split('"metadata"',1)[1].split("[",1)[1].lstrip())[0]["swath_number"]==11]
    desc=read(WORK/PRODUCT/f"shape{group}.json")
    h,w=desc["chunk_grid"]["configuration"]["chunk_shape"];nr,nc=desc["shape"]
    first,second=np.floor(np.array([nc/3,2*nc/3])/w).astype(int)
    rows=np.arange((nr-64)//h+1)
    hold=np.rint(np.linspace(0,rows[-1],7)).astype(int)
    train=np.setdiff1d(rows,hold)
    assert len(train)==9 and len(hold)==7 and not set(train)&set(hold)
    p=packets(group);prf=s["prf_hz"];k=s["model_slope_hz_per_s"]
    assert all(p[r*h+63]["pri"]==1/prf==p[r*h]["pri"] for r in rows)
    mid=(nr-1)/(2*prf)
    t=np.array([(((instrument.utc(p[r*h])-instrument.utc(p[0])).total_seconds()+
                   (instrument.utc(p[r*h+63])-instrument.utc(p[0])).total_seconds())/2)-mid for r in rows])
    x=np.array([observe(group,r,first,h,w,prf) for r in train])
    y=np.array([observe(group,r,second,h,w,prf) for r in hold])
    fits=[corrected(t[train],x[:,j],k,t[hold],y[:,j],prf) for j in range(5)]
    prev,=[item for item in read(HERE.parent/"adriatic_beam_check/scan.json")["data"] if item["swath"]=="IW2"]
    assert abs(fits[0]["test"]["official"]["median_abs_Hz"]-prev["range_bands"][1]["signed_median_circular_abs_error_Hz"])<1e-6
    sensitivity={key:{"four_subbands_median_abs_Hz":[f["test"].get(key,{}).get("median_abs_Hz") for f in fits[1:]]}
                 for key in fits[0]["test"]}
    # Sub-swath labels are retained in the antenna tables, but not in this merged DCE table.
    grd=next(EARLIER.glob("*0B26/annotation_vh.xml"))
    root=ET.parse(grd);records=root.findall(".//dcEstimate")
    from datetime import datetime,timezone
    center=instrument.utc(p[0]).timestamp()+mid
    timed=lambda s:datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()
    dc=min(records,key=lambda v:abs(timed(v.findtext("azimuthTime"))-center))
    flags={v.tag for v in root.iter() if "ambig" in v.tag.lower()}
    q=root.find(".//dopplerCentroidQuality")
    qa=dict(date="2022-10-06",native_swath="IW2",same_slice=grd.parent.name,
        processing_method=q.findtext("dcMethod"),granule_doppler_uncertain=q.findtext("dopplerCentroidUncertainFlag")=="true",
        number_fine_blocks=len(records),quality_flagged_blocks=sum(v.findtext("dataDcRmsErrorAboveThreshold")=="true" for v in records),
        closest_time_block_unambiguous_subswath=dc.findtext("swath") is not None,
        closest_time_block_rms_flag=dc.findtext("dataDcRmsErrorAboveThreshold")=="true",
        closest_time_block_rms_Hz=float(dc.findtext("dataDcRmsError")),
        time_offset_to_closest_annotation_s=abs(timed(dc.findtext("azimuthTime"))-center),
        closest_fine_estimation_window_s=timed(dc.findtext("fineDceAzimuthStopTime"))-timed(dc.findtext("fineDceAzimuthStartTime")),
        explicitly_stored_ambiguity_tags=sorted(flags),precise_orbit_sha256=registry["precise_orbit"]["sha256"])
    write(HERE/"results.json",dict(swath="IW2",range_bands_overlap=False,overlapping_pulses_between_train_and_test=0,
           train_raw_windows=len(train),held_raw_windows=len(hold),pulse_count_per_window=64,official_scan_rate_Hz_s=k,
           full_band=fits[0],quarter_band_sensitivity=sensitivity,official_annotation=qa,
           circular_invariance_to_integer_PRF_verified=True,new_radar_bytes=0,per_facility_aperture_evaluations=0))


if __name__=="__main__":
    main()
