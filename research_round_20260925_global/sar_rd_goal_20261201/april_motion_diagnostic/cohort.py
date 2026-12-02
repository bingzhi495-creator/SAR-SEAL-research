"""Bind the registered historical phase model to the April geometry and original reference cohort."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import shape,Point
from shapely.ops import unary_union
from shapely.prepared import prep

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"october_motion_diagnostic"))
import physical as old
from physical import ROOT,DATA,C,GEO,G2X,read,write,digest,summary,slope
sys.path.insert(0,str(ROOT/"range_grid_validation"))
from validate_grid import EPOCH,GPS_AT_REF,precise_orbit
sys.path.insert(0,str(ROOT/"public_segment_geometry"))
from ais_extent import collect,seconds
from ais_range import position

FROM_WGS=Transformer.from_crs(4326,32633,always_xy=True)
TO_WGS=Transformer.from_crs(32633,4326,always_xy=True)


class AprilSite(old.Site):
    def project_delta(self,d):
        length=np.linalg.norm(d)
        if not length:
            return self.xy.copy()
        lon,lat,_=GEO.fwd(*self.ll,np.degrees(np.arctan2(d[0],d[1])),length)
        return np.asarray(FROM_WGS.transform(lon,lat))


def make_site(group,t,xy,vel,orbit,lag,carrier):
    ll=TO_WGS.transform(*xy)
    lon,lat=np.deg2rad(ll)
    ground=np.asarray(G2X.transform(*ll,0.))
    basis=np.array([[-np.sin(lon),-np.sin(lat)*np.cos(lon)],
                    [np.cos(lon),-np.sin(lat)*np.sin(lon)],[0.,np.cos(lat)]])
    tc=t-EPOCH.timestamp()
    tx=tc-lag
    rx=tc-lag+2*np.linalg.norm(orbit(tx)-ground)/C
    times=np.array([tx,rx])
    rays=orbit(times)-ground
    length=np.linalg.norm(rays,axis=1)
    u=rays/length[:,None]
    v=orbit(times,1)
    a=-u.sum(axis=0)@basis
    b=-((v-(u*v).sum(axis=1)[:,None]*u)/length[:,None]).sum(axis=0)@basis
    along=v.mean(axis=0)@basis
    return AprilSite(group,t,xy,ll,vel,np.stack((a,b)),u.sum(axis=0),along/np.linalg.norm(along),
                     ground,basis,times,orbit,carrier)


def local_vector(site,point):
    a,_,d=GEO.inv(*site.ll,*TO_WGS.transform(*point))
    return d*np.array([np.sin(np.deg2rad(a)),np.cos(np.deg2rad(a))])


def read_real():
    meta=read(ROOT/"denmark_rd_blind_search/blind_search.json")
    geometries=read(ROOT/"public_segment_geometry/private/matched_bursts.geojson")["features"]
    groups=meta["groups"]
    polygons={g:shape(geometries[g]["geometry"]) for g in groups}
    archive=ROOT/"new_public_intake/private/aisdk-2024-04-03.zip"
    tracks,crc=collect(archive,prep(unary_union(list(polygons.values())).envelope.buffer(.05)))
    previous=read(ROOT/"source_sea_background/results.json")
    assert crc==previous["historical_archive_crc32"]
    orbit=precise_orbit()
    source=ROOT/"range_grid_validation/private"
    external_orbit,=source.glob("S1A_OPER_AUX_POEORB_*.EOF")
    assert "V20240402T225942_20240404T005942" in external_orbit.name
    xml=[ET.parse(p) for p in sorted(source.glob("S1A_IW_GRDH_*.xml"))]
    assert len(xml)==3
    assert {x.findtext(".//adsHeader/missionId") for x in xml}=={"S1A"}
    orbits={int(x.findtext(".//adsHeader/absoluteOrbitNumber")) for x in xml}
    fc,={float(x.findtext(".//radarFrequency")) for x in xml}
    assert orbits=={53265}
    refs=defaultdict(dict);sites=defaultdict(list);status=Counter();gaps=[];sample=[];domains={}
    for g in groups:
        info=geometries[g]["properties"]
        assert info["index"]==g and info["swath"]=="IW3"
        epoch_pair=np.asarray([seconds(info[n]) for n in ("raw_start","raw_end")])
        t=epoch_pair.mean()
        f=ROOT/"denmark_rd_blind_search/private/new"/f"domain_{g}.wkb"
        assert digest(f)==meta["private_file_commitments"][f.name]
        domains[g]=from_wkb(f.read_bytes())
        base=ROOT/"denmark_iw3_repeat/private"/str(g)
        packets=read(base/"timing.json")
        record=read(ROOT/"denmark_iw3_repeat"/f"intake_{g}.json")
        clock=read(base/f"power_clock_{g}.json")
        assert record["channel"]=="VH" and record["nominal_pulses"]==len(packets)
        p=packets[0];pri=p["pri"];lag=p["rank"]*pri+p["swst"]
        assert abs(pri-clock["pri_s"])<1e-12 and abs(lag-clock["rank_swst_s"])<1e-12
        raw=np.array([s["coarse_time"]+s["fine_time"]-GPS_AT_REF for s in packets])
        terr=float(np.max(np.abs(raw[[0,-1]]-(epoch_pair-EPOCH.timestamp()))))
        assert terr<.001
        start=np.arange(0,len(packets)-63,16)
        np.testing.assert_allclose((raw[start]+raw[start+63])/2,clock["centres_s"],rtol=0,atol=1e-6)
        sample.append(dict(pri_s=pri,spacing_hz=1/(64*pri),aperture_s=63*pri,endpoint_error_ms=1000*terr))
        for key,points in tracks.items():
            ll=position(points,t)
            if ll is None or not polygons[g].covers(Point(*ll)):
                continue
            xy=np.array(FROM_WGS.transform(*ll))
            if not domains[g].covers(Point(*xy)):
                continue
            refs[key][g]=xy
            timed=defaultdict(set)
            for ts,lon,lat in points:
                timed[ts].add((lon,lat))
            detail,flag=slope((sorted(timed),timed),t)
            status[flag]+=1
            if detail is not None:
                vel,span=detail;gaps.append(span)
                sites[key].append(make_site(g,t,xy,vel,orbit,lag,fc))
    assert len(refs)==previous["unique_reference"]==34 and sum(map(len,refs.values()))==previous["reference_burst_pairs"]==38
    qa=[s.residuals() for ss in sites.values() for s in ss]
    obs=read(ROOT/"range_grid_validation/grid_result.json")
    out=dict(platform="Sentinel-1A",polarization="VH",catalog_absolute_orbit=53265,source_crs=32633,
        compared_october_absolute_orbit=56269,compared_october_crs=3035,source_precise_orbit=external_orbit.name,
        reference_count=len(refs),distinct_with_velocity=len(sites),records=sum(map(len,refs.values())),usable_records=len(qa),
        statuses=dict(status),speeds_mps=summary([np.linalg.norm(s.en) for rows in sites.values() for s in rows]),
        bracket_spans_s=summary(gaps),source_carrier_hz=fc,clock={k:summary([r[k] for r in sample]) for k in sample[0]},
        source_tie_slant_residual_m=obs["range_residual_relative_to_grd_m"]["precise"],
        source_tie_time_residual_ms=obs["zero_doppler_time_residual_relative_to_grd_ms"]["precise"],
        physical_checks={k:summary([r[k] for r in qa]) for k in qa[0]},historical_source_member_crc=crc)
    assert all(r["zero_m"]<1e-9 and r["v_reverse_m"]<1e-8 and r["freq_hz"]<1 and r["delay_m"]<3 for r in qa)
    return refs,dict(sites),domains,out
