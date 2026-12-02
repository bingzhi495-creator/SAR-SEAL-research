"""Bounded historical signal windows from two bursts in one Sentinel-1 datatake.

All geographic, range, Doppler and signal arrays are kept in memory. Public products
contain pooled measurements. Only checksum-bound source metadata and ordinary small
source byte ranges are cached locally.
"""
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
import json
import re
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import CubicHermiteSpline, LinearNDInterpolator, RegularGridInterpolator
from scipy.signal import fftconvolve
import shapely
from shapely.geometry import Point
import tifffile
import zstandard

from metadata import HERE, PRIVATE, save
from admit import instrument, load_scopes, PRODUCT
from structures import old_registry, year_end, screen
from partial_static_rd import coordinates, get, packets
from pyproj import Transformer

C = 299792458.0
N = 64
CAP = 12_000_000
DAY = datetime(2022, 10, 6, 5, 19, 43, tzinfo=timezone.utc)
XYZ = Transformer.from_crs(4979, 4978, always_xy=True)
GY, GX = np.mgrid[-7:8, -7:8]
RING = (GX**2 + GY**2 >= 16) & (GX**2 + GY**2 <= 49)


def seconds(s):
    t = datetime.fromisoformat(s.removeprefix("UTC=").rstrip("Z")).replace(tzinfo=timezone.utc)
    return (t - DAY).total_seconds()


def orbit():
    eof, = PRIVATE.glob("S1A_OPER_AUX_POEORB*.EOF")
    root = ET.parse(eof)
    assert seconds(root.findtext(".//Validity_Start")) < 0 < 35 < seconds(root.findtext(".//Validity_Stop"))
    rows = [(r, seconds(r.findtext("UTC"))) for r in root.findall(".//OSV")]
    rows = [(r,t) for r,t in rows if -180 < t < 200]
    def values(keys):
        return [[float(r.findtext(k)) for k in keys] for r, _ in rows]
    return CubicHermiteSpline([t for _,t in rows], values(("X","Y","Z")), values(("VX","VY","VZ")), extrapolate=False)


def registry(domain):
    before = old_registry()
    out = []
    for r in year_end():
        if r["key"] not in before:
            continue
        pt, status, role = before[r["key"]]
        same = np.linalg.norm(np.subtract(screen.project(pt.x,pt.y), screen.project(r["pt"].x,r["pt"].y))) <= 100
        if status and same and r["year"] <= 2020 and r["kind"] in ("fmi", "nui") and r["detail"] in ("","stcr","scr") and domain.covers(r["pt"]):
            out.append((r["pt"],role))
    assert len(out)==50 and sum(role for _,role in out)==22 and len({p.wkb for p,_ in out})==50
    return out


class Grid:
    def __init__(self, entry):
        self.entry = entry
        self.folder = PRIVATE/entry["product"]
        self.xml = ET.parse(self.folder/"annotation_vh.xml")
        pts = np.asarray(sorted(tuple(float(v.findtext(k)) for k in ("line","pixel","longitude","latitude","height"))
                                for v in self.xml.findall(".//geolocationGridPoint")))
        self.axes = [np.unique(pts[:,i]) for i in (0,1)]
        self.interp = RegularGridInterpolator(tuple(self.axes),pts[:,2:].reshape(*(len(a) for a in self.axes),3))
        self.approx = LinearNDInterpolator(pts[:,2:4],pts[:,:2])

    def center(self,point):
        ll=np.array([point.x,point.y])
        p=self.approx(ll)
        if not np.isfinite(p).all() or self.margin(p)<34:
            return None
        for _ in range(5):
            j=np.stack([(self.interp(p+d)[:,:2]-self.interp(p-d)[:,:2])/.2 for d in ([.1,0],[0,.1])],axis=2)
            p += np.linalg.solve(j,(ll-self.interp(p)[:,:2])[...,None])[...,0]
        assert np.max(abs(self.interp(p)[0,:2]-ll))<1e-7
        return p[0] if self.margin(p)>=34 else None

    def margin(self,p):
        return min(np.min(p),np.min([a[-1] for a in self.axes]-p))

    def window(self,rc):
        overview=np.rint((rc-1.5)/4).astype(int) + np.stack((GY,GX),axis=-1)
        llh=self.interp(overview*4+1.5)
        xyz=np.stack(XYZ.transform(*np.moveaxis(llh,-1,0)),axis=-1)
        return overview,llh,xyz

    @lru_cache(maxsize=None)
    def reader(self):
        url=self.entry["measurement"]
        header=get(url+"?adriatic_header=1",self.folder/"tiff_prefix.bin",(0,1048575),1048576)
        with tifffile.TiffFile(BytesIO(header)) as t:
            a=t.pages[2]
            assert a.dtype.name=="uint16" and int(a.compression)==8 and a.is_tiled
            assert max(abs(np.asarray(a.shape)*4-np.asarray(t.pages[0].shape)))<4
            h,w=a.tilelength,a.tilewidth
            nc=(a.shape[1]+w-1)//w
            offsets,sizes=a.dataoffsets,a.databytecounts
            decode=a.decode
        @lru_cache(maxsize=96)
        def tile(i):
            start,size=offsets[i],sizes[i]
            buf=get(url+f"?adriatic_tile={i}",self.folder/f"tile_{i}.bin",(start,start+size-1),size)
            return decode(buf,i)[0][0,:,:,0]
        def read_window(rc):
            rr,cc=np.moveaxis(rc,-1,0)
            idx=rr//h*nc+cc//w
            v=np.empty(rr.shape)
            for i in np.unique(idx):
                s=idx==i
                v[s]=tile(i)[rr[s]%h,cc[s]%w].astype("f8")**2
            return v
        return read_window


def physical(grid, p, sub, aux):
    doc=grid.xml
    down, = [v for v in doc.findall(".//downlinkInformation") if v.findtext("swath")==sub]
    fs=float(down.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))
    assert int(down.findtext("downlinkValues/rank"))==p["rank"]
    assert abs(float(down.findtext("downlinkValues/pri"))-p["pri"])<1e-12
    assert abs(fs - 4*37.53472224e6*{8:3/7,11:4/11,9:5/16}[p["range_decimation"]])<1e-5
    rep, = [v for v in doc.findall(".//replicaInformation") if v.findtext("swath")==sub]
    assert rep.findtext("referenceReplica/chirpSource")=="Nominal"
    cal, = [v for v in aux.iter("internalCalibrationParams") if v.findtext("swath")==sub and v.findtext("polarisation")=="VH"]
    steer, = [v for v in aux.iter("swathParams") if v.findtext("swath")==sub]
    dt=p["rank"]*p["pri"]+p["swst"]
    origin=dt+float(aux.findtext(".//deltaTSuppr"))-float(rep.findtext("referenceReplica/timeDelay"))-float(cal.findtext("swstBias"))
    return dt,fs,origin,float(doc.findtext(".//radarFrequency")),float(steer.findtext("radarParams/azimuthSteeringRate"))


def point_stats(v):
    a=np.asarray(v)
    if not a.size:
        return dict(n=0,above=None,median_db=None)
    return dict(n=len(a),above=int(np.sum(a>0)),median_db=float(np.median(a)))


def echo_plan(h, sites, orb, aux):
    p=h["packet"]
    nr,nc=h["shape"];ch,w=h["ch"]
    pri=p["pri"]; t0=(h["first"]-DAY).total_seconds(); mid=t0+(nr-1)*pri/2
    assert ch>=N
    configs=[physical(s["grid"],p,h["swath"],aux) for s in sites]
    centers=[s["xyz"][7,7] for s in sites]
    def discrepancy(row):
        t=t0+(row*ch+(N-1)/2)*pri
        diff=[]
        for xyz,(dt,fs,base,fc,steer) in zip(centers,configs):
            _,f=coordinates(xyz,t,orb,dt,fs,base,fc)
            rate=2*fc/C*np.linalg.norm(orb(mid,1))*np.deg2rad(steer)
            diff.append(abs(f-rate*(t-mid)))
        return np.median(diff)
    row=min(range((nr-N)//ch+1),key=discrepancy)
    url=instrument.RESOLVE+PRODUCT+f"/burst_{h['i']}/"
    folder=PRIVATE/f"ordinary_{h['i']}";folder.mkdir(exist_ok=True)
    pp=packets(url,folder,row*ch+N)[row*ch:]
    assert len(pp)==N
    keys=("swst","rank","samples_per_line","range_decimation","tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate","swath_number","pri")
    assert all(q["signal_type_name"]=="echo" and q["sync_marker_valid"] and not q["error_flag"] and all(q[k]==p[k] for k in keys) for q in pp)
    assert (np.diff([q["pri_count"] for q in pp])==1).all()
    times=np.array([(instrument.utc(q)-DAY).total_seconds() for q in pp])
    assert np.max(abs(np.diff(times)-pri))<=2e-5
    t=(times[0]+times[-1])/2
    fs=configs[0][1];n=round(fs*p["tx_pulse_length"])
    plans=[]
    for site,(dt,fs,origin,fc,steer) in zip(sites,configs):
        col,f=coordinates(site["xyz"],t,orb,dt,fs,origin,fc)
        low=int(np.floor(col.min())); high=int(np.floor(col.max()))+1
        if low<0 or high>=nc-n+1:
            continue
        endblock=(high+n-1)//w
        plans.append((site,col,f,range(low//w,endblock+1)))
    needed=sorted({i for _,_,_,parts in plans for i in parts})
    address=instrument.TREE+PRODUCT+f"/burst_{h['i']}/echo/c/{row}?recursive=false&limit=100"
    tree=json.loads(get(address,folder/f"tree_{row}.json"))
    entries={int(r["path"].split("/")[-1]):int(r["size"]) for r in tree if r["type"]=="file"}
    return dict(row=row,files=needed,sizes=entries,sites=plans,folder=folder,url=url,h=h,fs=fs,n=n,
                discrepancy=float(discrepancy(row)),elapsed_s=float(times[-1]-times[0]))


def measure(plan):
    h=plan["h"];ch,w=h["ch"];row=plan["row"];n=plan["n"];p=h["packet"]
    tt=np.arange(n)/plan["fs"]
    chirp=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*tt+.5*p["tx_ramp_rate"]*tt**2))
    chirp/=np.linalg.norm(chirp)
    blocks={}
    for i in plan["files"]:
        blob=get(plan["url"]+f"echo/c/{row}/{i}",plan["folder"]/f"ordinary_{row}_{i}.zst",size=plan["sizes"][i])
        arr=zstandard.ZstdDecompressor().decompress(blob,max_output_size=ch*w*8)
        blocks[i]=np.frombuffer(arr,"<c8").reshape(ch,w)[:N]
    window=np.hanning(N)[:,None]
    out=[];qa=[]
    for site,col,f,parts in plan["sites"]:
        raw=np.concatenate([blocks[i] for i in parts],axis=1)
        assert np.isfinite(raw).all() and np.any(raw.imag) and np.any(raw.real)
        rc=fftconvolve(raw,chirp[::-1].conj()[None,:],axes=1,mode="valid")
        er=max(abs(rc[i,j]-np.vdot(chirp,raw[i,j:j+n])) for i,j in ((0,0),(N-1,rc.shape[1]-1))) / np.max(abs(rc))
        aperture=rc*window
        power=abs(np.fft.fftshift(np.fft.fft(aperture,axis=0,norm="ortho"),axes=0))**2
        en=abs(power.sum()-np.sum(abs(aperture)**2))/power.sum()
        assert er<3e-6 and en<1e-11
        qa.append([float(er),float(en)])
        u=col-min(parts)*w
        j=np.floor(u).astype(int); assert j.min()>=0 and j.max()+1<power.shape[1]
        v=u-j
        def field(dop):
            x=dop*p["pri"]*N+N/2
            k=np.floor(x).astype(int);r=x-k
            def each(jj):
                return (1-r)*power[k%N,jj]+r*power[(k+1)%N,jj]
            return (1-v)*each(j)+v*each(j+1)
        avg=power.mean(0)
        focused=site["grid"].reader()(site["overview"])
        mask=site["water"] & (focused>0)
        if not mask[7,7] or np.sum(mask&RING)<12:
            continue
        fields=dict(signed=field(f),opposite=field(-f),frequency_mean=(1-v)*avg[j]+v*avg[j+1],focused=focused)
        contrast={}
        for name,value in fields.items():
            ring=np.median(value[mask&RING])
            assert ring>0 and value[7,7]>0
            v3=value[6:9,6:9][mask[6:9,6:9]]
            contrast[name]=[10*np.log10(value[7,7]/ring),10*np.log10(v3.max()/ring)]
        out.append(contrast)
    return out,qa


def run():
    _,_,pairs,domains,_=load_scopes()
    records=registry(domains["burst_water"])
    metadata=json.loads((HERE/"metadata.json").read_bytes())
    grids=[Grid(m) for m in metadata]
    mapping={}
    for i,(point,role) in enumerate(records):
        options=[(g,p) for g in grids if (p:=g.center(point)) is not None]
        if not options:
            continue
        g,rc=max(options,key=lambda v:v[0].margin(v[1]))
        ov,llh,xyz=g.window(rc)
        mapping[i]=dict(grid=g,overview=ov,llh=llh,xyz=xyz)
    orb=orbit()
    auxname,={m["aux_instrument"] for m in metadata}
    aux=ET.parse(PRIVATE/(auxname+"_instrument.xml"))
    cohorts={};center_ok=set();win_ok=set()
    for h,a,_ in pairs:
        if h["shape"][0]<1024 or h["ch"][0]<N:
            continue
        items={}
        t=(h["first"]-DAY).total_seconds()+(h["shape"][0]-1)*h["packet"]["pri"]/2
        for i,(pt,role) in enumerate(records):
            if i not in mapping or not a[6].covers(pt):
                continue
            s=mapping[i].copy()
            dt,fs,origin,fc,_=physical(s["grid"],h["packet"],h["swath"],aux)
            cols,_=coordinates(s["xyz"],t,orb,dt,fs,origin,fc)
            n=round(fs*h["packet"]["tx_pulse_length"])
            lateral=(cols>=0)&(np.floor(cols)+1<h["shape"][1]-n+1)
            if lateral[7,7]:
                center_ok.add(i)
            if not lateral.all():
                continue
            llh=s["llh"]
            water=shapely.intersects_xy(domains["burst_water"],llh[...,0],llh[...,1]) & shapely.intersects_xy(a[6],llh[...,0],llh[...,1])
            if not water[7,7] or np.sum(water&RING)<12:
                continue
            win_ok.add(i)
            if role:
                s["water"]=water
                items[i]=s
        if items:
            cohorts[h["i"]]=(h,items)
    used=set();plans=[];groupinfo=[];left=CAP
    for _ in range(2):
        if not cohorts:
            break
        k=min(cohorts,key=lambda x:(-len(set(cohorts[x][1])-used),x))
        h,members=cohorts.pop(k)
        new=sorted(set(members)-used)
        if not new:
            break
        used.update(new)
        plan=echo_plan(h,[members[i] for i in new],orb,aux)
        size=sum(plan["sizes"][i] for i in plan["files"])
        admitted=size<=left
        if admitted:
            left-=size
            plans.append(plan)
        groupinfo.append(dict(rank=len(groupinfo)+1,selected_new=len(new),actual_packet_range_windows=len(plan["sites"]),
                       compressed_bytes=size,within_budget=admitted,shape=h["shape"],aperture_s=plan["elapsed_s"],
                       median_geometry_steering_gap_hz=plan["discrepancy"],swath=h["swath"]))
    prerec=dict(whole_registry=50,explicit_pre2022_role=22,valid_focused_grid_centers=len(mapping),
                in_intact_group_midpoint_native_range=len(center_ok),in_complete_window_and_water_comparison=len(win_ok),
                eligible_with_early_role=sum(records[i][1] for i in win_ok),hard_echo_cap_bytes=CAP,
                registered_geometry_only_plans=groupinfo)
    save("coverage.json",prerec)
    allout=[];allqa=[]
    for j,plan in enumerate(plans):
        out,qa=measure(plan)
        allout.extend(out);allqa.extend(qa)
    summary={}
    if allout:
        for key in allout[0]:
            summary[key]={"center":point_stats([v[key][0] for v in allout]),
                          "central_3x3_max":point_stats([v[key][1] for v in allout])}
    save("signals.json",dict(official_geometric_reference_sites=50,priority_scope=22,
        unique_prioritized_small_windows=len(used),windows_with_actual_same_site_signals=len(allout),
        measured_baseline_echo_bytes=CAP-left,compressed_echo_blocks=sum(len(p["files"]) for p in plans),
        same_support_actual_focused_VH_and_native_VH=True, local_contrast=summary,
        signed_center_above_opposite=int(sum(v["signed"][0]>v["opposite"][0] for v in allout)),
        maximum_error_range_dot_and_parseval=np.max(allqa,axis=0).tolist() if allqa else None,
        individually_confirmed_native_radar_objects=None,complete_sea_scored_km2=None,ship_precision=None))


if __name__=="__main__":
    run()
