"""Historical velocity audit and one-pass range/range-rate consistency controls."""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import os
import sys
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Geod,Transformer
from shapely import from_wkb

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
LOCAL=DATA/"october_independent_pass/private"
sys.path.insert(0,str(ROOT/"october_reference_scoring"))
from score import collect,read_instrument,references,digest
sys.path.insert(0,str(ROOT/"october_independent_pass"))
from geometry import EPOCH,GPS_AT_REF,read_orbit
GEO=Geod(ellps="WGS84")
P2G=Transformer.from_crs(3035,4326,always_xy=True)
G2P=Transformer.from_crs(4326,3035,always_xy=True)
G2X=Transformer.from_crs(4979,4978,always_xy=True)
C=299792458.


def read(p):
    return json.loads(p.read_bytes())


def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def summary(xs):
    a=np.asarray(xs,dtype=float)
    return None if not a.size else dict(n=a.size,min=float(a.min()),median=float(np.median(a)),max=float(a.max()))


def slope(track,t):
    stamp,positions=track
    i=bisect_left(stamp,t)
    j=i-1
    k=i+1 if i<len(stamp) and stamp[i]==t else i
    if j<0 or k>=len(stamp) or max(t-stamp[j],stamp[k]-t)>30:
        return None,"no_distinct_two_sided_observations"
    a,b=positions[stamp[j]],positions[stamp[k]]
    if len(a)!=1 or len(b)!=1:
        return None,"conflicting_positions"
    a,b=next(iter(a)),next(iter(b))
    deg,_,d=GEO.inv(*a,*b)
    span=stamp[k]-stamp[j]
    v=d/span
    if not np.isfinite(v) or v>30:
        return None,"invalid_or_over_30_m_per_s"
    return (v*np.array([np.sin(np.radians(deg)),np.cos(np.radians(deg))]),span),"valid"


@dataclass
class Site:
    group:int
    utc:float
    xy:np.ndarray
    ll:tuple
    en:np.ndarray
    jac:np.ndarray
    u_sum:np.ndarray
    along_en:np.ndarray
    ground:np.ndarray
    basis:np.ndarray
    times:np.ndarray
    orbit:object
    carrier:float

    def delta(self,velocity):
        return np.linalg.solve(self.jac,[0.,-self.u_sum@self.basis@velocity])

    def project_delta(self,d):
        length=np.linalg.norm(d)
        if not length:
            return self.xy.copy()
        angle=np.degrees(np.arctan2(d[0],d[1]))
        lon,lat,_=GEO.fwd(*self.ll,angle,length)
        return np.asarray(G2P.transform(lon,lat))

    def residuals(self):
        d=self.delta(self.en)
        unit=self.basis@self.en
        moved=self.ground+self.basis@d
        rng=lambda t,x:np.linalg.norm(self.orbit(t)-x,axis=1).sum()
        rate=lambda t,x,v: (rng(t+.02,x+.02*v)-rng(t-.02,x-.02*v))/.04
        zero=self.delta(np.zeros(2))
        return dict(zero_m=float(np.linalg.norm(zero)),v_reverse_m=float(np.linalg.norm(d+self.delta(-self.en))),
                    delay_m=float(abs(rng(self.times,moved)-rng(self.times,self.ground))),
                    freq_hz=float(abs(rate(self.times,moved,np.zeros(3))-rate(self.times,self.ground,unit))*self.carrier/C),
                    norm_delta_m=float(np.linalg.norm(d)),across_m=float(abs(np.cross(self.along_en,d))),
                    slant_km=float(np.linalg.norm(self.orbit(self.times[0])-self.ground)/1000))


def make_site(group,t,xy,velocity,orbit,lag,carrier):
    ll=P2G.transform(*xy)
    lon,lat=np.deg2rad(ll)
    q=np.array(G2X.transform(*ll,0))
    east=np.array([-np.sin(lon),np.cos(lon),0])
    north=np.array([-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)])
    basis=np.stack((east,north),axis=1)
    tc=t-EPOCH.timestamp()
    tx=tc-lag
    rx=tc+2*np.linalg.norm(orbit(tx)-q)/C-lag
    times=np.array([tx,rx])
    r=orbit(times)-q
    length=np.linalg.norm(r,axis=1)
    u=r/length[:,None]
    v=orbit(times,1)
    a=-u.sum(axis=0)@basis
    b=-((v-(u*v).sum(axis=1)[:,None]*u)/length[:,None]).sum(axis=0)@basis
    along=v.mean(axis=0)@basis
    return Site(group,t,xy,ll,velocity,np.stack((a,b)),u.sum(axis=0),along/np.linalg.norm(along),
                q,basis,times,orbit,carrier)


def read_historical():
    lock=read(ROOT/"october_independent_pass/blind.json")
    domains={}
    for g in lock["groups"]:
        p=LOCAL/f"domain_{g}.wkb"
        assert digest(p)==lock["private_file_commitments"][p.name]
        domains[g]=from_wkb(p.read_bytes())
    people=DATA/"october_focus_reference/private/matched_bursts.geojson"
    inst=read_instrument(people,lock["groups"])
    obs,crc,n=collect(DATA/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip",[v[1] for v in inst.values()])
    refs,cohort=references(obs,inst,domains,G2P.transform)
    old=read(ROOT/"october_reference_scoring/results.json")
    assert cohort==old["cohort"] and crc==old["day_archive_crc32"] and n==old["rows_streamed"]
    orbit_path=LOCAL/(LOCAL/"orbit_name.txt").read_text().strip()
    assert orbit_path.name==read(ROOT/"october_independent_pass/geocheck.json")["orbit_product"]
    orbit=read_orbit(orbit_path)
    carrier=set()
    for source in read(ROOT/"october_independent_pass/product_xml.json")["sources"]:
        if source["member"]=="annotation/iw-vv.xml":
            f=LOCAL/"official_xml"/source["product"]/"annotation_vv.xml"
            assert digest(f)==source["sha256"]
            carrier.add(float(ET.parse(f).findtext(".//radarFrequency")))
    fc,=carrier
    clocks={};sampling=[]
    for g,(_,t) in inst.items():
        raw=DATA/"october_echo_intake/private"
        if g!=1: raw=raw/"groups"/str(g)
        packets=read(raw/"timing.json")
        starts=np.array([x["coarse_time"]+x["fine_time"]-GPS_AT_REF for x in packets])
        pri=packets[0]["pri"]
        assert abs(np.mean(starts[[0,-1]])-(t-EPOCH.timestamp()))<.001
        clocks[g]=packets[0]["rank"]*pri+packets[0]["swst"]
        sampling.append(dict(pri_s=pri,df_hz=1/(64*pri),aperture_s=63*pri,
                             timing_error_ms=abs(np.mean(starts[[0,-1]])-(t-EPOCH.timestamp()))*1000))
    sites={};stats=Counter();gaps=[]
    for key,where in refs.items():
        sites[key]=[]
        for g,xy in sorted(where.items()):
            t=inst[g][1]
            detail,status=slope(obs[key],t)
            stats[status]+=1
            if detail:
                en,gap=detail;gaps.append(gap)
                sites[key].append(make_site(g,t,xy,en,orbit,clocks[g],fc))
    qa=[s.residuals() for rows in sites.values() for s in rows]
    # An orbit tangent toward +x above a flat plane; surface motion away from the
    # sensor must give a negative along-track static displacement for equal Doppler.
    R,V,v=900000.,7500.,3.
    synthetic=np.linalg.solve([[0,2*np.cos(.5)],[-2*V/R,0]],[0,2*v])
    assert np.isclose(synthetic[0],-R*v/V) and abs(synthetic[1])<1e-12
    diagnostics=dict(eligible_known=len(refs),eligible_burst_records=sum(map(len,refs.values())),
        usable_known=sum(bool(s) for s in sites.values()),usable_burst_records=len(qa),
        multiple_eligible_bursts=sum(len(s)>1 for s in refs.values()),statuses=dict(stats),bracket_span_s=summary(gaps),
        speed_mps=summary([np.linalg.norm(s.en) for rows in sites.values() for s in rows]),
        source_carrier_hz=fc,burst_timing={k:summary([s[k] for s in sampling]) for k in sampling[0]},
        equations={k:summary([r[k] for r in qa]) for k in qa[0]},flat_analytic_check_m=float(synthetic[0]),
        historical_source_member_crc=crc,accounted_day_rows=n)
    assert all(r["zero_m"]<1e-9 and r["v_reverse_m"]<1e-8 and r["freq_hz"]<1 and r["delay_m"]<3 for r in qa)
    return refs,sites,domains,diagnostics
