"""Choose new SF Dec05 looks using true PVP and independently check same-window vessel coverage."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"sf_dec05_rd_detection"))
import replay as core
from beam_mask import Beam
from sample import PublicFile


N=64
FX0=33472
FX=2048
FRACTIONS=(.1,.2,.3,.4,.5,.6,.7,.8,.9)
METADATA_CAP=900_000
MAX_ECHO=3_145_728
PUB=BASE/"sf_dec05_rd_detection"
DATA=core.read(PUB/"lock.json")
OLD=DATA["source"]


class Bounded(PublicFile):
    def part(self, offset, count):
        if self.total_read + count > METADATA_CAP:
            raise ValueError("Metadata-only public byte cap")
        data=super().part(offset,count)
        if self.etag!=OLD["source_etag"]:
            raise ValueError("Waveform ETag differs from original public object")
        return data


def sha(data):
    return sha256(data).hexdigest()


def save(name,value):
    path=HERE/name
    body=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=body:
        raise ValueError(f"Immutable scope does not match: {name}")
    if not path.exists():
        path.write_bytes(body)
    return sha(body)


def pvp_beam(src, meta, baseline, channel, first):
    _,xml,blocks,_,_=meta
    stride=int(xml.findtext("Data/NumBytesPVP"))
    base=int(channel.findtext("PVPArrayByteOffset"))
    pvp0,size=blocks["PVP"]
    offset=pvp0+base+first*stride
    count=N*stride
    if offset+count>pvp0+size:
        raise ValueError("Observed PVP aperture exceeds declared channel")
    raw=src.part(offset,count)

    class OneSpan:
        def part(self,s,n):
            if (s,n)!=(offset,count):
                raise ValueError("Science PVP fields demand different observed records")
            return raw

    _,p=core.pvp_array(OneSpan(),meta,first,N)
    def field(path,n):
        node=xml.find("PVP/"+path)
        k=int(node.findtext("Offset"))*8
        if int(node.findtext("Size"))!=n or k+8*n>stride:
            raise ValueError("Observed published antenna field is out of PVP bounds")
        return np.ndarray((N,n),dtype=">f8",buffer=raw,offset=k,strides=(stride,8)).astype(float)

    def frame(prefix,old):
        x,y=(field(f"{prefix}Antenna/{prefix}AC{axis}",3) for axis in ("X","Y"))
        eb=field(f"{prefix}Antenna/{prefix}EB",2)
        if (np.any(eb!=0) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(y))
            or not np.allclose(np.linalg.norm(x,axis=1),1,rtol=0,atol=1e-10)
            or not np.allclose(np.linalg.norm(y,axis=1),1,rtol=0,atol=1e-10)
            or not np.allclose(np.einsum("ij,ij->i",x,y),0,rtol=0,atol=1e-10)):
            raise ValueError("Alternate PVP aperture needs another qualified antenna model")
        return replace(old,position=p[prefix+"Pos"],axis_x=x,axis_y=y,electronic=eb)

    width=int(channel.findtext("NumSamples"))
    p["SC0"]=p["SC0"]+FX0*p["SCSS"]
    limit=p["SC0"]+(FX-1)*p["SCSS"]
    common_frequency=(np.all(p["SC0"]>=p["FX1"]) and np.all(limit<=p["FX2"]))
    if (width<FX0+FX or np.any(p["SIGNAL"]!=1) or any(not np.isfinite(x).all() for x in p.values()) or
        not np.all(np.diff(p["TxTime"])>0) or not common_frequency or np.ptp(p["SCSS"])!=0.):
        return None
    spacing=float(np.median(p["SCSS"]))
    shift=np.fft.fftshift(np.fft.fftfreq(FX,spacing))
    delay=shift[(shift>=p["TOA1"].max())&(shift<=p["TOA2"].min())]
    if len(delay)<64:
        return None
    beam=Beam(frame("Tx",baseline.tx),frame("Rcv",baseline.rx),xml,p|{"delay":delay},{},{})
    echo,echo_size=blocks["SIGNAL"]
    signal_offset=echo+int(channel.findtext("SignalArrayByteOffset"))
    starts=signal_offset+((first+np.arange(N,dtype=np.int64))*width+FX0)*8
    if starts.min()<echo or starts.max()+8*FX>echo+echo_size:
        raise ValueError("Preselected CF8 chunk range exceeds declared block")
    return p,beam,starts,sha(raw)


def locus(p,sign,xyz,wet,beam):
    seen=np.ones((len(xyz),5),dtype=bool)
    for half in (slice(None),slice(0,N//2),slice(N//2,None)):
        a={k:v[half] for k,v in p.items()}
        start,step=a["SC0"],a["SCSS"]
        low=float(np.max(np.maximum(start,a["FX1"])))
        high=float(np.min(np.minimum(start+(FX-1)*step,a["FX2"])))
        first=np.maximum(np.ceil((low-start)/step-1e-10).astype(int),0)
        last=np.minimum(np.floor((high-start)/step+1e-10).astype(int),FX-1)
        bins=int(min(last-first+1))
        if bins<64:
            return [np.zeros_like(wet) for _ in range(3)]
        d=np.fft.fftshift(np.fft.fftfreq(bins,float(np.median(step))))
        delay=d[(d>=a["TOA1"].max())&(d<=a["TOA2"].min())]
        if len(delay)<64:
            return [np.zeros_like(wet) for _ in range(3)]
        num=len(a["TxTime"])
        period=(a["TxTime"][-1]-a["TxTime"][0])/(num-1)
        hz=np.fft.fftshift(np.fft.fftfreq(num,period))
        carrier=float(np.median(start+first*step))
        f,_,lo,hi=core.geometry(xyz.reshape(-1,3),a,carrier,sign)
        seen &= core.inside_spectrum(f,lo,hi,delay,hz,half.stop is None and half.start is None).reshape(-1,5)
    full=np.zeros_like(wet)
    full[wet]=seen.all(axis=1)
    ring=core.convolve(full.astype(np.int32),core.RING,mode="constant")
    full &= ring>=core.RING_MIN
    gains=beam.gain_min(xyz)
    out=[]
    for threshold in (-3,-6):
        mask=np.zeros_like(wet)
        mask[wet]=np.min(gains,axis=1)>=threshold
        out.append(mask&full)
    return [full,*out]


def compare_refs(tracks,foot,inset,xy,masks,clocks):
    names=("geometry","model_3db","model_6db")
    by={}
    accepted={k:set() for k in names}
    moved={k:set() for k in names}
    for f,scope in masks.items():
        refs={}
        for key,samples in tracks.items():
            candidates=core.eligible({key:samples},foot,core.WaterMask(inset),clocks[f])
            if not candidates:
                continue
            roles,=candidates
            coords=np.asarray([p for p,_ in roles])
            refs[key]=(np.column_stack(core.TO_UTM.transform(*coords.T)),np.array([ok for _,ok in roles]))
        report={}
        for k in names:
            current=set()
            moving=set()
            for key,(points,speed) in refs.items():
                admitted=core.within_grid(points,scope[k],xy)
                if admitted.any():
                    current.add(key)
                if (admitted&speed).any():
                    moving.add(key)
            accepted[k]|=current
            moved[k]|=moving
            report[k]=dict(covered=len(current),moving=len(moving))
        by[f]=report|{"candidate_civil_inset_references":len(refs)}
    return dict(by_look=by,unique_same_supported_aperture={k:{"covered":len(accepted[k]),"moving":len(moved[k])}
                  for k in names},different_georeferenced_ship_identities_stored=False)


def main():
    job,stem=core.SCENES[core.CASE]
    url=core.ARCHIVE+f"{job}/{stem}/{stem}"
    with ThreadPoolExecutor(max_workers=3) as pool:
        area=pool.submit(core.radar_identity,url)
        coast=pool.submit(core.mapped_water,("california_cusp",core.WATER["california_cusp"]))
        official=pool.submit(core.load_beam)
        foot,_,radar=area.result()
        _,shore,_,inset=coast.result()
        base=official.result()
    if (inset is None or radar["cphd"]!=OLD["cphd_url"] or
        shore.get("geometry_response_sha256")!=DATA["shoreline"]["geometry_response_sha256"]):
        raise ValueError("Same exact shoreline or CPHD binding did not reproduce")
    xy,wet,xyz,area=core.image_scope(foot,inset)
    src=Bounded(OLD["cphd_url"])
    src.session.trust_env=False
    windows={}; measured={}; clocks={}; log={}
    try:
        meta=core.metadata(src)
        _,xml,_,sign,fmt=meta
        if fmt!="CF8" or src.etag!=OLD["source_etag"]:
            raise ValueError("Public input is not matching unmodified CF8 acquisition")
        channel,=xml.findall("Data/Channel")
        total=int(channel.findtext("NumVectors"))
        epoch=datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        for f in FRACTIONS:
            first=OLD["vectors"][0] if f==.5 else round(f*(total-1))-N//2
            obs=pvp_beam(src,meta,base,channel,first)
            if obs is None:
                log[f]=dict(first=first,result="observed PVP outside fixed shared-band or valid-signal condition")
                continue
            p,beam,starts,tag=obs
            clocks[f]=tuple(epoch+timedelta(seconds=float(t)) for t in p["TxTime"][[0,-1]])
            q,primary,sensitivity=locus(p,sign,xyz,wet,beam)
            windows[f]=(p,beam,starts,(q,primary,sensitivity))
            log[f]=dict(first=first,bound_true_pvp_sha256=tag,model_cells=[int(m.sum()) for m in (q,primary,sensitivity)],
                sample_bounds_instant_band_Hz=[float(p["SC0"].min()),float((p["SC0"]+(FX-1)*p["SCSS"]).max())],
                utc=[t.isoformat() for t in clocks[f]],mask_sha256=sha(primary.tobytes()))
            print("Observed PVP-only candidate",f,log[f]["model_cells"],flush=True)
        wanted=[.5]
        previous=windows[.5][3][1].copy()
        span=previous.copy()
        if int(previous.sum())!=DATA["areas_and_alert_counts"]["model_3db"]["grid_cells"]:
            raise ValueError("Model-only support did not reproduce the original 2671 cells")
        pending=[f for f in windows if f!=.5]
        for _ in range(2):
            if not pending:
                break
            f=max(pending,key=lambda i:(int((windows[i][3][1]&~span).sum()),-log[i]["first"]))
            extra=windows[f][3][1]&~span
            if not extra.any():
                break
            wanted.append(f)
            span|=extra
            pending.remove(f)
        staged=save("geometry_lock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
                   source_sha256=sha(Path(__file__).read_bytes()),echo_etag=src.etag,
                   earlier_lock_sha256=sha((PUB/"lock.json").read_bytes()),observed_metadata_bytes=src.total_read,
                   independently_queried_original_beam_metadata_bytes=base.metadata["metadata_bytes"],
                   record_pulse_count=total,nominal_inset_water_km2=area,look_reports=log,
                   geometry_only_selected_fractions=wanted,planned_union_3db_mask_cells=int(span.sum()),
                   prospective_primary_model_original_cells=int(previous.sum()),separate_AIS_and_raw_selection=True))
        print("Selected physical areas before echo and AIS",wanted,int(span.sum()),flush=True)
        if len(wanted)==1:
            return
        amount=0
        actual={}
        for f in wanted:
            p,beam,starts,_=windows[f]
            z=core.read_signal(src.url,src.etag,src.size,starts)
            amount+=int(z.size*8)
            if not np.isfinite(z).all() or not z.real.any() or not z.imag.any() or amount>MAX_ECHO:
                raise ValueError("Exact narrow-band CF8 waveform incomplete or exceeded budget")
            tag=sha(z.astype("<c16").tobytes())
            if f==.5 and tag!=OLD["raw_complex_values_sha256"]:
                raise ValueError("Earlier measured central 64 signal does not exactly reproduce")
            raw=z*p.get("AmpSF",np.ones(N))[:,None]
            _,scopes,summary,details=core.scan(raw,p,sign,xy,wet,xyz,beam)
            actual[f]=dict(grid_cells={k:w["grid_cells"] for k,w in summary.items()},rd_shape=details["full_rd_shape"],
                           signal_sha256=tag,physical_mask_sha256={k:sha(m.tobytes()) for k,m in scopes.items()})
            if np.any(scopes["model_3db"]&~windows[f][3][1]):
                raise ValueError("Actual supported cell failed the prior geometry-only mask")
            measured[f]=scopes
            print("Actual 64-pulse waveform scope",f,actual[f]["grid_cells"],flush=True)
        if not np.array_equal(measured[.5]["model_3db"],previous):
            raise ValueError("Baseline measured area and relative model do not reproduce")
        full={key:np.logical_or.reduce([m[key] for m in measured.values()]) for key in measured[.5]}
        echo=save("measured.json",dict(geometry_lock_sha256=staged,actual_echo_bytes=amount,
                   measured_by_look=actual,actual_primary_3db_area_km2=float(full["model_3db"].sum()*core.GRID**2/1e6),
                   scope_area_km2={k:float(v.sum()*core.GRID**2/1e6) for k,v in full.items()},
                   gain_3db_new_cells=int((full["model_3db"]&~previous).sum()),scope_locked_before_reference=True,
                   absolute_antenna_calibration_available=False))
    finally:
        src.close()
    _,_,foot_ref,_,ref_source,tracks=core.read_pass(core.CASE)
    if not foot_ref.equals_exact(foot,tolerance=1e-10):
        raise ValueError("Independent reference footprint changed")
    result=compare_refs(tracks,foot,inset,xy,measured,clocks)
    if result["by_look"][.5]["model_3db"]!={"covered":4,"moving":1}:
        raise ValueError("Prior 4-ref and 1-moving primary reference counts do not reproduce")
    save("reference.json",dict(measured_lock_sha256=echo,AIS=ref_source,**result,
                               actual_precision_recall_and_unknown_background_identities_unavailable=True))
    print("Matched official physical coverage across the same look",result,flush=True)


if __name__=="__main__":
    main()
