"""Historical static-site contrast in one registered Finnish VV burst. Publishes aggregate statistics only.

Before opening any baseline echo, choose the catalogue group containing most sites
(earliest on ties). Use one common 96-pulse Hann aperture inside one physical chunk.
Choose its slow-time block by the median absolute difference between geometric Doppler
and a symmetric linear steering approximation. Use all registered sites, the same
4x overview lattice and the full 15x15 window as the focused comparison. Require
complete chirp support. Estimate intensity at signed and opposite Doppler, and at
the full frequency mean. Stop before reading samples if 12 MB including all echo
blocks would be exceeded. No position or decision is refined using the signal.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import RegularGridInterpolator, CubicHermiteSpline
from scipy.signal import fftconvolve
import shapely
from shapely.geometry import Point, shape
from shapely.ops import unary_union
import zstandard

HERE = Path(__file__).resolve().parent
C = 299792458.
NFFT = 96
CAP = 12_000_000
DAY = datetime(2021, 9, 22, 15, 49, 39, tzinfo=timezone.utc)
BASE = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
TREE = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"
GPS = datetime(1980, 1, 6, tzinfo=timezone.utc)


def read(path):
    return json.loads(path.read_bytes())


def clock(x):
    return datetime.fromisoformat(x.removeprefix("UTC=").rstrip("Z")).replace(tzinfo=timezone.utc)


def packet_time(p):
    return p["coarse_time"] - (DAY - GPS).total_seconds() - 18 + p["fine_time"]


def get(url, path, br=None, size=None):
    if path.exists():
        raw = path.read_bytes()
    else:
        with requests.Session() as s:
            s.auth = lambda req: req
            headers = {"Accept-Encoding": "identity"}
            if br:
                headers["Range"] = f"bytes={br[0]}-{br[1]}"
            with s.get(url, headers=headers, timeout=(15, 45), stream=True) as r:
                r.raise_for_status()
                if br:
                    assert r.status_code == 206 and r.headers["Content-Range"].startswith(f"bytes {br[0]}-{br[1]}/")
                if size is not None and r.headers.get("Content-Length") is not None:
                    assert int(r.headers["Content-Length"]) == size
                raw = r.content
        if size is not None:
            assert len(raw) == size
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(path)
    if size is not None:
        assert len(raw) == size
    return raw


def packets(url, dest, needed):
    # Read just enough of the leading JSON packet list to recover our measured UTCs.
    decoder = json.JSONDecoder()
    raw = b""
    block = 262144
    for k in range(32):
        raw += get(url + f"zarr.json?instrument_segment={k}", dest/f"packet_{k}.bin",
                   (k*block, (k+1)*block-1), size=block)
        text = raw.decode("utf8")
        start = text.index("[", text.index('"metadata"')) + 1
        rows = []
        for _ in range(needed):
            while start < len(text) and text[start] in " ,\t\r\n":
                start += 1
            try:
                row, start = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                break
            rows.append(row)
        if len(rows) == needed:
            return rows
    raise ValueError("Instrument packet list exceeded bounded input")


def orbital(path):
    rows = [(s, (clock(s.findtext("UTC"))-DAY).total_seconds()) for s in ET.parse(path).findall(".//OSV")]
    rows = [(s,t) for s,t in rows if abs(t)<180]
    p = [[float(s.findtext(k)) for k in ("X","Y","Z")] for s,t in rows]
    v = [[float(s.findtext(k)) for k in ("VX","VY","VZ")] for s,t in rows]
    return CubicHermiteSpline([t for s,t in rows], p, v, extrapolate=False)


def site_grid(xml, ll, inverse):
    doc = ET.parse(xml)
    tab = np.array(sorted([tuple(float(z.findtext(k)) for k in ("line","pixel","longitude","latitude","height"))
                           for z in doc.findall(".//geolocationGridPoint")]))
    axes = tuple(np.unique(tab[:,j]) for j in (0,1))
    interp = RegularGridInterpolator(axes, tab[:,2:].reshape(len(axes[0]),len(axes[1]),3))
    rc, margin = inverse(xml,ll)
    assert np.all(margin>=32)
    centers = np.rint((rc-1.5)/4)
    y,x = np.mgrid[-7:8,-7:8]
    pixel = (centers[:,None,None,:] + np.stack((y,x),axis=-1)[None])*4+1.5
    return interp(pixel),rc,margin


def coordinates(xyz,t,orb,dt,fs,origin,fc):
    tx = orb(t-dt); rx0 = orb(t)
    a = tx-xyz
    rt = np.linalg.norm(a,axis=-1)
    b = rx0 + (2*rt/C-dt)[...,None]*orb(t,1)-xyz
    rr = np.linalg.norm(b,axis=-1)
    rate = (a@orb(t-dt,1))/rt + (b@orb(t,1))/rr
    return ((rt+rr)/C-origin)*fs, -fc*rate/C


def summary(field,water):
    y,x=np.mgrid[-7:8,-7:8]
    circle = ((x*x+y*y>=16)&(x*x+y*y<=49))[None] & water
    refs = [np.median(v[m]) for v,m in zip(field,circle)]
    assert np.min([m.sum() for m in circle])>=12 and np.min(refs)>0
    ctr = 10*np.log10(field[:,7,7]/refs)
    peak = 10*np.log10(field[:,6:9,6:9].max(axis=(1,2))/refs)
    def report(v):
        return dict(n=len(v),above_ring=int((v>0).sum()),median_dB=float(np.median(v)),
                    min_max_dB=[float(min(v)),float(max(v))])
    return dict(center=report(ctr),central_3x3_max=report(peak)),ctr


def run(project,data,invalid_reader_check=False):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    from pyproj import Transformer
    from focused_fixed import footprint_inverse
    from finland import PRODUCT
    cache = data/HERE.name
    dest = cache/"partial_static_rd"; dest.mkdir(exist_ok=True)
    source = data/"finnish_independent_sea"; metadata = source/"metadata"/PRODUCT; local=source/"private"
    ll = np.load(cache/"registered_facility_VV.npz",allow_pickle=False)["ll"]
    assert ll.shape==(8,2) and read(HERE/"focused_fixed.json")["usable_focused_windows"]==len(ll)
    features=read(cache/"matched.geojson")["features"]
    member = {v["properties"]["index"]:[i for i,p in enumerate(ll) if shape(v["geometry"]).covers(Point(*p))]
              for v in features}
    group=min(member,key=lambda k:(-len(member[k]),k))
    assert len(member[group])==len(ll)
    geometry=shape(next(v for v in features if v["properties"]["index"]==group)["geometry"])
    meta=read(metadata/f"shape{group}.json")
    nr,nc=meta["shape"];h,w=meta["chunk_grid"]["configuration"]["chunk_shape"]
    assert meta["data_type"]=="complex64" and [q["name"] for q in meta["codecs"]]==["bytes","zstd"]
    s=(metadata/f"prefix{group}.bin").read_bytes().decode()
    first=json.JSONDecoder().raw_decode(s,s.index("{",s.index("[",s.index('"metadata"'))))[0]
    assert first["swath_number"]==11 and first["range_decimation"]==11 and nr>=NFFT and h>=NFFT
    files=sorted((local/"official_xml").glob("*/annotation_vv.xml"))
    xml=max(files,key=lambda x:float(footprint_inverse(x,ll)[1].min()))
    doc=ET.parse(xml);header=doc.find(".//adsHeader")
    assert (header.findtext("missionId"),header.findtext("polarisation"),header.findtext("absoluteOrbitNumber"))==("S1B","VV","28813")
    receipt=read(xml.parent/"annotation_vv.xml.json")
    assert hashlib.sha256(xml.read_bytes()).hexdigest()==receipt["sha256"]
    llh,_,_=site_grid(xml,ll,footprint_inverse)
    transform=Transformer.from_crs(4979,4978,always_xy=True)
    xyz=np.stack(transform.transform(*np.moveaxis(llh,-1,0)),axis=-1)
    dt=first["rank"]*first["pri"]+first["swst"]
    sw="IW2"
    down,=[v for v in doc.findall(".//downlinkInformation") if v.findtext("swath")==sw]
    fs=float(down.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))
    assert abs(float(down.findtext("downlinkValues/pri"))-first["pri"])<1e-12 and int(down.findtext("downlinkValues/rank"))==first["rank"]
    n=round(fs*first["tx_pulse_length"])
    auxname,=set(re.findall(r"S1B_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}",(xml.parent/"manifest.safe").read_text(encoding="utf8")))
    aux=ET.parse(local/(auxname+"_instrument.xml"))
    cal,=[k for k in aux.iter("internalCalibrationParams") if k.findtext("swath")==sw and k.findtext("polarisation")=="VV"]
    rep,=[k for k in doc.findall(".//replicaInformation") if k.findtext("swath")==sw]
    assert rep.findtext("referenceReplica/chirpSource")=="Nominal"
    origin=dt + float(aux.findtext(".//deltaTSuppr"))-float(rep.findtext("referenceReplica/timeDelay"))-float(cal.findtext("swstBias"))
    fc=float(doc.findtext(".//radarFrequency")); orb=orbital(next(local.glob("S1B_OPER_AUX_POEORB*.EOF")))
    pri=first["pri"]; t0=packet_time(first); mid=t0+(nr-1)*pri/2
    sensor_swath,=[v for v in aux.iter("swathParams") if v.findtext("swath")==sw]
    steering=float(sensor_swath.findtext("radarParams/azimuthSteeringRate"))
    if invalid_reader_check:
        steering=float(doc.findtext(".//azimuthSteeringRate"))
        assert steering==float(next(v for v in aux.iter("swathParams") if v.findtext("swath")=="IW1").findtext("radarParams/azimuthSteeringRate"))
    ksteer=2*fc/C*np.linalg.norm(orb(mid,1))*np.deg2rad(steering)
    def cost(k):
        t=t0+(k*h+(NFFT-1)/2)*pri
        return float(np.median(abs(coordinates(xyz[:,7,7,:],t,orb,dt,fs,origin,fc)[1]-ksteer*(t-mid))))
    row=min(range((nr-NFFT)//h+1),key=cost)
    url=BASE+PRODUCT+f"/burst_{group}/"
    p=packets(url,dest,row*h+NFFT)[row*h:]
    keys=("rank","swst","swath_number","range_decimation","pri","samples_per_line","tx_pulse_start_freq","tx_ramp_rate","tx_pulse_length")
    assert len(p)==NFFT and all(all(q[k]==first[k] for k in keys) and q["sync_marker_valid"]
                    and not q["error_flag"] and q["signal_type_name"]=="echo" for q in p)
    times=np.array([packet_time(q) for q in p])
    assert np.all(np.diff([q["pri_count"] for q in p])==1) and max(abs(np.diff(times)-pri))<2e-5
    time=(times[0]+times[-1])/2
    col,f=coordinates(xyz,time,orb,dt,fs,origin,fc)
    lower=int(np.floor(col.min()));upper=int(np.floor(col.max()))+1
    assert 0<=lower<upper<nc-n+1
    left=lower//w;right=(upper+n-1)//w
    listing=json.loads(get(TREE+PRODUCT+f"/burst_{group}/echo/c/{row}?recursive=false&limit=100",dest/f"tree_{row}.json"))
    entries={int(v["path"].split("/")[-1]):int(v["size"]) for v in listing if v["type"]=="file"}
    wanted=list(range(left,right+1))
    total=sum(entries[k] for k in wanted)
    existing=sum(v.stat().st_size for v in dest.glob("raw_*.zst"))
    pending=sum(entries[k] for k in wanted if not (dest/f"raw_{row}_{k}.zst").is_file())
    assert existing+pending<=CAP and (right+1)*w<=nc, "Predeclared echo budget or edge exceeded"
    rec=dict(protocol="common 96-pulse Hann aperture; geometry-only chunk selection by median mismatch to approximate steering Doppler; charted static sites; no new whole-burst search",
        method_source="https://sentiwiki.copernicus.eu/web/s1-processing",
        catalogue_memberships={str(k):len(v) for k,v in member.items() if v},raw_group=group,
        registered_sites=len(ll), catalogue_union_unique=len(set(i for v in member.values() for i in v)),
        baseline_variable="echo VV IW2 complex64",raw_shape=[nr,nc],storage_chunk=[h,w],
        selected_pulses=NFFT,aperture_s=float(times[-1]-times[0]),frequency_bin_hz=1/(NFFT*pri),sampling_hz=fs,
        replica_samples=n,echo_chunks=len(wanted),echo_payload_bytes=total,hard_echo_cap_bytes=CAP,
        all_unique_echo_bytes_including_reader_check=existing+pending, IW2_aux_steering_deg_per_second=steering,
        steering_validation="Use swath-specific AUX_INS IW2 steering. The merged GRD product-level steering field equals IW1. An initial reader check used that merged value and was excluded before reviewing contrasts.",
        sites_with_complete_range_support=int(np.sum(np.all((col>=lower)&(col<upper),axis=(1,2)))),
        median_angular_model_mismatch_Hz=cost(row),calibration="IW2 rank, PRI, range sampling frequency, AUX_INS VV SWST bias, suppression, nominal replica delay, and same-pass precise orbit.",
        search_area_km2=None,raw_RD_object_identity=None)
    # Snapshot the plan before reading actual signal intensities.
    (dest/("invalid_reader_plan.json" if invalid_reader_check else "plan.json")).write_text(json.dumps(rec,indent=2,allow_nan=False),encoding="utf8")
    blocks=[]
    for k in wanted:
        raw=get(url+f"echo/c/{row}/{k}",dest/f"raw_{row}_{k}.zst",size=entries[k])
        decom=zstandard.ZstdDecompressor().decompress(raw,max_output_size=h*w*8)
        blocks.append(np.frombuffer(decom,dtype="<c8").reshape(h,w)[:NFFT])
    raw=np.concatenate(blocks,axis=1)
    assert np.isfinite(raw).all() and np.any(raw.imag) and np.any(raw.real)
    t=np.arange(n)/fs
    chirp=np.exp(2j*np.pi*(first["tx_pulse_start_freq"]*t+.5*first["tx_ramp_rate"]*t*t)).astype("c8")
    rc=fftconvolve(raw,chirp[::-1].conj()[None,:],mode="valid",axes=1)/np.linalg.norm(chirp)
    err=max(abs(rc[i,j]-np.vdot(chirp.astype("c16"),raw[i,j:j+n].astype("c16"))/np.linalg.norm(chirp))
            for i in (0,NFFT//2,NFFT-1) for j in (0,rc.shape[1]//2,rc.shape[1]-1))/np.max(abs(rc))
    assert err<1.e-5
    window=np.hanning(NFFT)[:,None];a=rc*window
    power=abs(np.fft.fftshift(np.fft.fft(a,axis=0),axes=0))**2/np.sum(window**2)
    parseval=abs(power.sum()*np.sum(window**2)/NFFT-np.sum(abs(a)**2))/np.sum(abs(a)**2)
    assert parseval<1.e-9
    col=col-left*w
    ix=col.astype(int);frac=col-ix
    assert ix.min()>=0 and ix.max()<power.shape[1]-1
    def signal(freq):
        fx=freq*pri*NFFT+NFFT//2;l=np.floor(fx).astype(int);u=fx-l
        def at(i):
            return (1-u)*power[l%NFFT,i]+u*power[(l+1)%NFFT,i]
        return (1-frac)*at(ix)+frac*at(ix+1)
    mean=power.mean(axis=0)
    fields={"geometric_signed":signal(f),"opposite_sign":signal(-f),"frequency_mean":(1-frac)*mean[ix]+frac*mean[ix+1]}
    box=geometry.envelope
    ocean=unary_union([shapely.make_valid(shape(x["geometry"])).intersection(box) for x in
                       read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]])
    water=shapely.intersects_xy(ocean,llh[:,:,:,0],llh[:,:,:,1]) & shapely.intersects_xy(geometry,llh[:,:,:,0],llh[:,:,:,1])
    y,x=np.mgrid[-7:8,-7:8]; ring=((x*x+y*y>=16)&(x*x+y*y<=49))[None]&water
    focus=np.load(cache/"registered_facility_VV.npz",allow_pickle=False)["power"]
    assert focus.shape==f.shape and np.all(water[:,7,7])
    stats={}; ratios={}
    for k,v in {**fields,"same_lattice_focused_VV":focus}.items():
        assert np.isfinite(v).all() and v.min()>0
        stats[k],ratios[k]=summary(v,water)
    rec.update(matched_filter_relative_error=float(err),parseval_relative_error=float(parseval),
        water_mask="Natural Earth 1:10 million water plus official matched burst; masked ring at radii 4-7 in ~40 m GRD overview cells; single-center and uncorrected central 3x3 maximum.",
        ring_samples_per_site_minmax=[int(ring.sum((1,2)).min()),int(ring.sum((1,2)).max())],
        signed_center_higher_than_opposite_at_site_contrast=int((ratios["geometric_signed"]>ratios["opposite_sign"]).sum()),
        central_contrast=stats,scope="One short common measured aperture. The steered gain, local sea purity, tower scattering height and identity of individual radar returns are unresolved. A centered maximum has a selection advantage over a median. No full-aperture focusing or explicit range migration correction was applied; Doppler ambiguity can affect both signed controls. No ship observations are used.")
    if invalid_reader_check:
        return dict(status="Invalid for IW2; the scalar steering value in merged GRD equals the other sub-swath IW1. Retained solely to document the reader correction.",
                    wrong_steering_deg_per_s=steering,median_angular_model_mismatch_Hz=cost(row),
                    echo_payload_bytes=total,central_contrast=stats,
                    signed_center_higher_than_opposite=int((ratios["geometric_signed"]>ratios["opposite_sign"]).sum()))
    return rec


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path);parser.add_argument("data",type=Path)
    args=parser.parse_args()
    invalid=run(args.project,args.data,True)
    result=run(args.project,args.data)
    result["superseded_wrong_swath_steering"]=invalid
    (HERE/"partial_static_rd.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")

