"""Read a small official FX CPHD byte range and form a physically labeled differential RD window."""
import argparse
from datetime import datetime,timedelta
from pathlib import Path
import re
from urllib.parse import urlparse
from xml.etree import ElementTree as ET
import json

import numpy as np
import requests

C=299792458.
N_PULSES=64
SOURCE_HOSTS=("capella-open-data.s3.us-west-2.amazonaws.com",
              "umbra-open-data-catalog.s3.us-west-2.amazonaws.com","s3.us-west-2.amazonaws.com")
FORMATS={"CF8":">f4","CI4":">i2","CI2":"i1"}


class PublicFile:
    def __init__(self,url):
        address=urlparse(url)
        if address.scheme!="https" or address.hostname not in SOURCE_HOSTS or address.query or address.username:
            raise ValueError("Use an anonymous official archive asset URL")
        if address.hostname=="s3.us-west-2.amazonaws.com" and not address.path.startswith("/umbra-open-data-catalog/"):
            raise ValueError("Use the public Umbra archive")
        self.url=url
        self.session=requests.Session()
        self.session.auth=lambda req:req
        self.etag=None
        self.size=None
        self.total_read=0

    def part(self,start,amount):
        end=start+amount-1
        request={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
        if self.etag:
            request["If-Match"]=self.etag
        with self.session.get(self.url,headers=request,stream=True,timeout=(12,45),allow_redirects=False) as r:
            r.raise_for_status()
            m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
            if r.status_code!=206 or not m or tuple(map(int,m.groups()[:2]))!=(start,end):
                raise ValueError("Server did not return the exact requested byte range")
            size=int(m[3]);etag=r.headers.get("ETag")
            if self.size is not None and (size,etag)!=(self.size,self.etag):
                raise ValueError("Archive object changed across byte ranges")
            if not etag:
                raise ValueError("No archive ETag to bind the byte ranges")
            payload=r.content
            assert len(payload)==amount
            self.size,self.etag=size,etag
            self.total_read+=amount
            return payload

    def close(self):
        self.session.close()


def metadata(source):
    prefix=source.part(0,8192)
    head,sep,_=prefix.partition(b"\f\n")
    if not sep:raise ValueError("Cannot find CPHD file-header terminator")
    lines=head.decode("ascii").splitlines()
    version=lines[0]
    if not re.fullmatch(r"CPHD/1\.[01]\.[0-9]+",version):
        raise ValueError(f"Unsupported CPHD header {version}")
    dictionary=dict(tuple(x.split(" := ",1)) for x in lines[1:] if x.strip())
    offset,size=[int(dictionary[k]) for k in ("XML_BLOCK_BYTE_OFFSET","XML_BLOCK_SIZE")]
    xml=ET.fromstring(source.part(offset,size))
    for e in xml.iter(): e.tag=e.tag.split("}")[-1]
    domain=xml.findtext("Global/DomainType")
    sign=int(xml.findtext("Global/SGN"))
    signal=xml.findtext("Data/SignalArrayFormat")
    if domain!="FX" or signal not in FORMATS or xml.find("Data/SignalCompressionID") is not None or sign not in (-1,1):
        raise ValueError(f"Unsupported sample mode {domain}, {signal}, SGN={sign}")
    blocks={k:(int(dictionary[k+"_BLOCK_BYTE_OFFSET"]),int(dictionary[k+"_BLOCK_SIZE"])) for k in ("PVP","SIGNAL")}
    assert all(0<=start<start+n<=source.size for start,n in blocks.values())
    return version,xml,blocks,sign,signal


def pvp_array(source,meta,start_vec,count):
    version,xml,blocks,_,_=meta
    channel,=xml.findall("Data/Channel") if xml.find("Channel/RefChId") is None else [
        x for x in xml.findall("Data/Channel") if x.findtext("Identifier")==xml.findtext("Channel/RefChId")]
    base=int(channel.findtext("PVPArrayByteOffset"))
    stride=int(xml.findtext("Data/NumBytesPVP"))
    bounds=int(channel.findtext("NumVectors"))
    block,n=blocks["PVP"]
    if not 0<=start_vec<=start_vec+count<=bounds or base+(start_vec+count)*stride>n:
        raise ValueError("PVP reads would exceed the selected channel")
    payload=source.part(block+base+start_vec*stride,count*stride)
    fields={}
    for name in ("TxTime","RcvTime","SC0","SCSS","FX1","FX2","TOA1","TOA2","AmpSF","SIGNAL"):
        m=xml.find("PVP/"+name)
        if m is None:
            assert name in ("AmpSF","SIGNAL")
            continue
        off=int(m.findtext("Offset"))*8
        assert int(m.findtext("Size"))==1 and off+8<=stride
        code=m.findtext("Format")
        assert code==("I8" if name=="SIGNAL" else "F8")
        fields[name]=np.ndarray((count,),dtype=">i8" if name=="SIGNAL" else ">f8",
                               buffer=payload,offset=off,strides=(stride,)).copy()
    for name in ("TxPos","RcvPos","SRPPos"):
        v=xml.find("PVP/"+name)
        offset=int(v.findtext("Offset"))*8
        assert v.findtext("Format")=="X=F8;Y=F8;Z=F8;" and int(v.findtext("Size"))==3 and offset+24<=stride
        fields[name]=np.ndarray((count,3),dtype=">f8",buffer=payload,offset=offset,strides=(stride,8)).copy()
    return channel,fields


def read_window(source,meta,rank_fraction=None,*,pulse_count=N_PULSES):
    if not isinstance(pulse_count, int) or pulse_count < 2:
        raise ValueError("CPHD window must contain at least two whole pulses")
    _,xml,blocks,sign,signal=meta
    chosen=[v for v in xml.findall("Channel/Parameters") if v.findtext("Identifier")==xml.findtext("Channel/RefChId")]
    if not chosen:
        chosen=xml.findall("Channel/Parameters")
    record,=chosen
    channel,= [x for x in xml.findall("Data/Channel") if x.findtext("Identifier")==record.findtext("Identifier")]
    nvec=int(channel.findtext("NumVectors"))
    ref=int(record.findtext("RefVectorIndex")) if rank_fraction is None else round(rank_fraction*(nvec-1))
    ns=int(channel.findtext("NumSamples"))
    if nvec<pulse_count or not 0<=ref<nvec:
        raise ValueError("Insufficient declared pulse support around the reference vector")
    budget=min(8*pulse_count,nvec)
    scope=max(0,min(nvec-budget,ref-budget//2))
    _,params=pvp_array(source,meta,scope,budget)
    good=np.logical_and.reduce([np.isfinite(v).reshape(budget,-1).all(1) for v in params.values()])
    good &= (params["FX2"]>params["FX1"]) & (params["SCSS"]>0)
    if "SIGNAL" in params:good&=params["SIGNAL"]==1
    shortlisted=[i for i in range(len(good)-pulse_count+1) if good[i:i+pulse_count].all()
                 and (np.diff(params["TxTime"][i:i+pulse_count])>0).all()]
    if not shortlisted:raise ValueError("No complete, monotonically timed normal-signal window")
    i=min(shortlisted,key=lambda j:(abs(scope+j+(pulse_count-1)/2-ref),j))
    p={k:v[i:i+pulse_count] for k,v in params.items()}
    typ=np.dtype(FORMATS[signal])
    first=int(channel.findtext("SignalArrayByteOffset"))
    start,num=blocks["SIGNAL"]
    row_bytes=2*ns*typ.itemsize
    assert first+(scope+i+pulse_count)*row_bytes<=num
    raw=source.part(start+first+(scope+i)*row_bytes,pulse_count*row_bytes)
    iq=np.frombuffer(raw,dtype=typ).reshape(pulse_count,ns,2).astype(float)
    z=(iq[:,:,0]+1j*iq[:,:,1])*p.get("AmpSF",np.ones(pulse_count))[:,None]
    assert np.isfinite(z).all() and z.real.any() and z.imag.any()
    return z,p,scope+i


def calculate(sign,z,p):
    n=len(z)
    first=p["SC0"];spacing=p["SCSS"]
    df=float(np.median(spacing))
    fractional_spread=np.max(abs(spacing-df))/df
    if fractional_spread>2e-5:
        raise ValueError("Fast-time frequency spacing is not sufficiently stable for this pilot")
    low=float(np.max(np.maximum(first,p["FX1"])))
    high=float(np.min(np.minimum(first+(z.shape[1]-1)*spacing,p["FX2"])))
    base=np.maximum(np.ceil((low-first)/spacing-1e-10).astype(int),0)
    last=np.minimum(np.floor((high-first)/spacing+1e-10).astype(int),z.shape[1]-1)
    m=int(min(last-base+1))
    if m<64:raise ValueError("Insufficient shared frequency support")
    fx0=first+base*spacing
    band=z[np.arange(n)[:,None],base[:,None]+np.arange(m)]
    taper=np.hanning(m)
    values=band*taper
    fast=(np.fft.fft if sign==1 else np.fft.ifft)(values,axis=1,norm="ortho")
    delay=np.fft.fftshift(np.fft.fftfreq(m,df))
    valid=(delay>=max(p["TOA1"]))&(delay<=min(p["TOA2"]))
    if valid.sum()<64:raise ValueError("Insufficient valid differential-range support")
    # Evaluate each per-vector transform on the actual shared delay when spacing changes.
    ratio=spacing/df
    if fractional_spread>1e-11:
        migrated=np.empty((n,m),complex)
        f=np.fft.fftshift(np.fft.fftfreq(m))*m
        for i,a in enumerate(fast):
            idx=(f*ratio[i])%m
            k=np.floor(idx).astype(int)
            r=idx-k
            migrated[i]=(1-r)*a[k]+r*a[(k+1)%m]
        bands=migrated
    else:
        bands=np.fft.fftshift(fast,axes=1)
    center=float(np.median(fx0))
    rc=bands[:,valid]*np.exp(sign*2j*np.pi*(center-fx0[:,None])*delay[None,valid])
    reference_time=np.asarray(p["TxTime"],float)
    tm=(reference_time-reference_time[0])
    pri=(tm[-1]-tm[0])/(n-1)
    v=np.hanning(n)
    hz=np.fft.fftshift(np.fft.fftfreq(n,pri))
    deviation=float(max(abs(tm-pri*np.arange(n))))
    phase_limit=np.pi*deviation/pri
    exp=np.exp(-2j*np.pi*hz[:,None]*tm)
    direct=exp@(rc*v[:,None])/np.sqrt(n)
    regular=phase_limit<1e-6
    x=np.fft.fftshift(np.fft.fft(rc*v[:,None],axis=0,norm="ortho"),axes=0) if regular else direct
    fft_error=float(np.max(abs(x-direct))/max(np.max(abs(direct)),1e-30)) if regular else None
    if fft_error is not None:assert fft_error<1e-6
    e=float(np.sum(abs(fast)**2)/np.sum(abs(values)**2))
    assert abs(e-1)<1e-11
    idxs=np.flatnonzero(valid)[::max(1,int(valid.sum())//17)]
    audit=[]
    for i in (0,n//2,n-1):
        f=fx0[i]+np.arange(m)*spacing[i]-center
        independently=np.exp(-sign*2j*np.pi*delay[idxs,None]*f[None,:])@values[i]/np.sqrt(m)
        col=np.searchsorted(np.flatnonzero(valid),idxs)
        audit.append(float(np.max(abs(rc[i,col]-independently))/max(np.max(abs(independently)),1e-30)))
    err=max(audit)
    if err>0.03:raise ValueError(f"Frequency resampling disagrees with the direct sum ({err:.4f})")
    return dict(power=abs(x)**2,relative_range_m=C*delay[valid]/2,doppler_hz=hz,
                centered_carrier_hz=center,range_compressed=rc,
                aq=dict(actual_pulses=n,original_frequency_samples=z.shape[1],analyzed_frequency_samples=m,
                    fx_sample_spacing_hz=df,minimum_common_fx_band_hz=high-low,
                    frequency_scale_relative_spread=float(fractional_spread),
                    approximate_fast_resampling_used=bool(fractional_spread>1e-11),fast_relative_energy_error=abs(e-1),
                    checked_fast_direct_rel_error=err,slow_interval_s=pri,
                    slow_clock_residual_s=deviation,slow_used_uniform_fft=bool(regular),
                    slow_fft_vs_direct_rel_error=fft_error,fast_phase_sign=sign))


def run(url,cache,label,report):
    source=PublicFile(url)
    try:
        meta=metadata(source)
        x,p,start_vec=read_window(source,meta)
        view=calculate(meta[3],x,p)
        cache.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(cache/f"{label}.npz",power=view["power"],x=view["relative_range_m"],y=view["doppler_hz"])
        epoch=datetime.fromisoformat(meta[1].findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        begin,end=map(float,p["TxTime"][[0,-1]])
        tm=[(epoch+timedelta(seconds=t)).isoformat() for t in (begin, (begin+end)/2, end)]
        result=dict(sample_label=label,version=meta[0],classification="CPHD FX compensated differential RD",
             signal_binary_format=meta[4],file_size=source.size,public_bytes_received=source.total_read,
             start_vector=start_vec,transmitted_first_middle_last_utc=tm,
             shape=list(view["power"].shape),relative_range_spacing_m=float(np.diff(view["relative_range_m"])[0]),
             slow_doppler_spacing_hz=float(np.diff(view["doppler_hz"])[0]),
             phase_and_timing=view["aq"],known_ship_used=False,geographically_registered=False)
        print(json.dumps(result,indent=2,allow_nan=False))
        if report:report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    finally:
        source.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("url");p.add_argument("cache",type=Path)
    p.add_argument("label");p.add_argument("--report",type=Path);a=p.parse_args()
    assert re.fullmatch(r"[a-zA-Z0-9_-]+",a.label)
    run(a.url,a.cache,a.label,a.report)
