"""Run a small location-independent same-chain measurement, without targeting any facility."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re

import numpy as np
import requests
from scipy.signal import fftconvolve
import zstandard

from admit import HERE,PRODUCT,WORK,load_scopes,save,instrument


def prefix_packets(url,n=64):
    size=211000
    with requests.get(url,headers={"Range":f"bytes=0-{size-1}","Accept-Encoding":"identity"},
                      timeout=35,stream=True,auth=lambda req:req) as r:
        r.raise_for_status()
        assert r.status_code==206 and r.headers["Content-Range"].startswith(f"bytes 0-{size-1}/")
        text=r.content.decode("utf8")
    at=text.index("[",text.index('"metadata"'))+1
    decoder=json.JSONDecoder()
    ps=[]
    for j in range(n):
        while text[at].isspace() or text[at]==",":at+=1
        p,at=decoder.raw_decode(text,at)
        ps.append(p)
    assert all(p["signal_type_name"]=="echo" and p["sync_marker_valid"] and not p["error_flag"] for p in ps)
    assert np.all(np.diff([p["pri_count"] for p in ps])==1)
    return ps


def run():
    _,_,pairs,areas,_=load_scopes()
    # Only acquisition order, echo length and nominal water fraction enter selection.
    h,a,_=next(v for v in pairs if v[0]["shape"][0]>=1024 and v[1][4]/v[1][5]>=.75)
    base=instrument.RESOLVE+PRODUCT+f"/burst_{h['i']}/"
    ps=prefix_packets(base+"zarr.json?adriatic_baseline_packet_slice=1")
    p=ps[0]
    fs=4*37.53472224e6*{8:3/7,11:4/11,9:5/16}[p["range_decimation"]]
    cr,cc=h["ch"]
    n=round(fs*p["tx_pulse_length"])
    w=n+512-1
    nr,nc=math.ceil(64/cr),math.ceil(w/cc)
    mid=(h["shape"][1]//cc-nc)//2
    raw=np.empty((nr*cr,nc*cc),np.complex64)
    assert nr*nc*cr*cc*8<6000000
    chunks=[(y,x) for y in range(nr) for x in range(nc)]
    def one(ix):
        y,x=ix
        url=base+f"echo/c/{y}/{mid+x}"
        q=requests.get(url,timeout=45,auth=lambda req:req)
        q.raise_for_status()
        assert len(q.content)<cr*cc*8+1024
        decoded=zstandard.ZstdDecompressor().decompress(q.content,max_output_size=cr*cc*8)
        return ix,len(q.content),np.frombuffer(decoded,dtype="<c8").reshape(cr,cc)
    count=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for (y,x),length,z in pool.map(one,chunks):
            raw[y*cr:(y+1)*cr,x*cc:(x+1)*cc]=z
            count+=length
    slab=raw[:64,:w]
    assert np.isfinite(slab).all() and slab.real.any() and slab.imag.any()
    assert all(p[k]==q[k] for q in ps for k in ("pri","tx_pulse_start_freq","tx_ramp_rate","tx_pulse_length","range_decimation"))
    t=np.arange(n)/fs
    rep=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t))
    rep/=np.linalg.norm(rep)
    rc=fftconvolve(slab.astype("c16"),rep[::-1].conj()[None,:],mode="valid",axes=1)
    assert rc.shape==(64,512)
    e0=max(abs(rc[y,x]-np.vdot(rep,slab[y,x:x+n])) for y in (0,7,31,63) for x in (0,127,255,511))/np.max(abs(rc))
    aperture=rc*np.hanning(64)[:,None]
    rd=np.fft.fftshift(np.fft.fft(aperture,axis=0,norm="ortho"),axes=0)
    power=np.abs(rd)**2
    time=(abs(aperture)**2).sum(axis=0)
    e1=np.linalg.norm(power.sum(axis=0)-time)/np.linalg.norm(time)
    f=np.fft.fftshift(np.fft.fftfreq(64))
    e2=max(abs(np.sum(aperture[:,x]*np.exp(-2j*np.pi*f[y]*np.arange(64)))/8-rd[y,x])
           for x in (0,255,511) for y in (3,32,61))/np.max(abs(rd))
    assert max(e0,e1,e2)<1e-10 and np.isfinite(power).all() and np.all(power>=0)
    params={"$filter":"Collection/Name eq 'SENTINEL-1' and contains(Name,'S1A_IW_GRDH_1SDV') and contains(Name,'045317_056AF5') and ContentDate/Start lt 2022-10-06T05:20:18.000Z and ContentDate/End gt 2022-10-06T05:19:41.000Z","$top":15}
    listing=requests.get("https://catalogue.dataspace.copernicus.eu/odata/v1/Products",params=params,timeout=30,auth=lambda req:req)
    listing.raise_for_status()
    grds=[row["Name"].removesuffix(".SAFE") for row in listing.json()["value"] if "_COG." not in row["Name"]]
    files=[]
    for parent in sorted(grds):
        baseurl=f"https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2022/10/6/IW/DV/{parent}"
        url=baseurl+"/measurement/iw-vh.tiff"
        with requests.get(url,headers={"Range":"bytes=0-15","Accept-Encoding":"identity"},timeout=30,
                          auth=lambda req:req,stream=True) as q:
            marker=q.raw.read(16)
            assert q.status_code==206 and re.fullmatch(r"bytes 0-15/\d+",q.headers["Content-Range"])
            assert marker[:4] in (b"II*\x00",b"MM\x00*",b"II+\x00",b"MM\x00+")
            files.append(dict(grd=parent,range_header=True,archive_bytes=int(q.headers["Content-Range"].split("/")[-1]),measurement_url=url))
    save(HERE/"native.json",dict(group_ordinal=h["i"],swath=h["swath"],focused_burst_area_water_fraction=a[4]/a[5],
        group_shape=h["shape"],publisher_chunk_shape=h["ch"],time_utc=[instrument.utc(ps[k]).isoformat() for k in (0,-1)],
        compressed_echo_chunks=len(chunks),compressed_echo_bytes=count,native_iq_dtype=str(raw.dtype),echo_crop_shape=list(slab.shape),
        fraction_nonzero=float(np.count_nonzero(slab)/slab.size),range_compressed_shape=list(rc.shape),
        range_doppler_power_shape=list(power.shape),chirp_samples=n,doppler_hz_per_bin=1/(64*p["pri"]),slant_metres_per_sample=299792458/(2*fs),
        direct_range_correlation_error=float(e0),frequency_energy_error=float(e1),explicit_dft_error=float(e2),
        physical_slab_geocoded=False,facilities_assigned_to_this_slab=0,focused_VH_measurements=files,
        aligned_area_km2=None,complete_targets=None))


if __name__=="__main__":
    run()
