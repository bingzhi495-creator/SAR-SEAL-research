"""Fit measured TOPS illumination envelopes to a fixed list of historical RD alerts."""
import argparse
from hashlib import md5, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from pyproj import Geod, Transformer
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "october_tops_window_transfer"
sys.path.insert(0, str(PRIOR))
from transfer_windows import anchor_centers, build, read, sample_power, save, score_historical

AUX = "S1A_AUX_CAL_V20190228T092500_G20240327T102320"
AUX_URL = "https://sar-mpc.eu/download/aba4c7b4-72bc-4680-b82e-6735182c2527/"
AUX_MD5 = "e52f432c4d801879aad0a68cf29fdfb1"
AUX_BYTES = 626089
SHIFTS = np.arange(-1800, 1801, 60)
MIN_SCORE = .35
MIN_GAIN = .04
MAX_SPLIT_GAP = 240
MAX_ACCEPT_SHIFT = 1500
CLUTTER_COLS = (-10,-6,6,10)


def aux_cal(project, data):
    folder = data / "october_independent_pass/private/official_xml"
    prior = read(project/"october_independent_pass/product_xml.json")["sources"]
    manifests = [folder/r["product"]/"manifest.safe" for r in prior if r["member"]=="manifest.safe"]
    names = [set(re.findall(r"S1A_AUX_CAL_V\d{8}T\d{6}_G\d{8}T\d{6}",p.read_text(encoding="utf8")))
             for p in manifests]
    assert len(names)==3 and all(n=={AUX} for n in names)
    body = None
    for proxy in (True,False,True,False):
        try:
            with requests.Session() as session:
                session.trust_env = proxy
                session.auth = lambda r:r
                with session.get(AUX_URL,timeout=(7,15),stream=True,
                                 headers={"Accept-Encoding":"identity"}) as response:
                    response.raise_for_status()
                    received = response.raw.read(AUX_BYTES+1)
            if len(received)==AUX_BYTES and md5(received).hexdigest()==AUX_MD5:
                body = received
                break
        except (OSError,requests.RequestException):
            continue
    if body is None:
        raise OSError("Same-acquisition AUX_CAL was not fully verified")
    with ZipFile(BytesIO(body)) as archive:
        member, = (n for n in archive.namelist() if n.startswith(AUX+".SAFE/") and n.endswith("-aux-cal.xml"))
        assert archive.getinfo(member).file_size < 4_000_000
        xml = ET.fromstring(archive.read(member))
    part, = (n for n in xml.iter("calibrationParams")
             if n.findtext("swath")=="IW3" and n.findtext("polarisation")=="VV")
    p = part.find("azimuthAntennaPattern")
    increment = float(p.findtext("azimuthAngleIncrement"))
    db = np.fromstring(p.findtext("values"),sep=" ")
    assert db.size==int(p.find("values").attrib["count"]) and db.size%2 and increment>0
    angle = np.deg2rad((np.arange(db.size)-db.size//2)*increment)
    gain = 10.**((db-db.max())/10.)
    info = dict(official_aux_cal=AUX, bytes_read=len(body), md5=AUX_MD5,
                archive_sha256=sha256(body).hexdigest(), manifest_count=len(manifests),
                pattern_values=len(db),declared_azimuth_increment_deg=increment,
                azimuth_at_maximum_deg=float(np.rad2deg(angle[np.argmax(gain)])))
    return angle,gain,info


def candidate_axis(lon, lat, xyz, t, lag, orbit, geod, geo_to_xyz, geo_to_map, speed_of_light):
    lo,la=np.deg2rad([lon,lat])
    east=np.array([-np.sin(lo),np.cos(lo),0.])
    north=np.array([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)])
    basis=np.stack((east,north),axis=1)
    tx=orbit(t-lag)
    rt=np.linalg.norm(xyz-tx)
    rx=orbit(t)+orbit(t,1)*(2*rt/speed_of_light-lag)
    look1=(xyz-tx)/rt
    look2=(xyz-rx)/np.linalg.norm(xyz-rx)
    rho=(look1+look2)@basis
    rho /= np.linalg.norm(rho)
    direction=orbit(t,1)@basis
    direction -= (rho@direction)*rho
    course=float(np.rad2deg(np.arctan2(*direction)))
    lons,lats,_=geod.fwd(np.full(SHIFTS.shape,lon),np.full(SHIFTS.shape,lat),
                        np.full(SHIFTS.shape,course),SHIFTS)
    xy = np.array(geo_to_map.transform(lons,lats)).T
    xyz_fit = np.array(geo_to_xyz.transform(lons,lats,np.zeros(SHIFTS.shape))).T
    return xy,xyz_fit


def fit(obs, candidates, selector):
    y = obs[selector]
    x = candidates[:,selector]
    y = y-y.mean()
    x = x-x.mean(axis=1,keepdims=True)
    denominator = np.linalg.norm(y)*np.linalg.norm(x,axis=1)
    score = np.divide(x@y, denominator, out=np.full(len(x),-1.),where=denominator>0)
    best = int(np.argmax(score))
    return best,score


def fit_angles(xy, group, model, angle, angular_gain, orbit, geo, clock,
               geo_to_xyz, geo_to_map, map_to_geo, geod, geometry, speed_of_light):
    power, guide, t = model
    pri=clock["pri_s"]
    lag=clock["rank_swst_s"]
    fc=geo["carrier_hz"]
    lon,lat=map_to_geo.transform(*xy)
    center=np.array(geo_to_xyz.transform(lon,lat,0.0))
    nominal, rate=geometry(center[None],t,lag,orbit,fc)
    r=(nominal-geo["physical_range_origin_s"])*geo["fs"]
    center_power, supported=sample_power(power,rate,r,pri)
    if not supported.all():
        return None
    flank = [sample_power(power,rate,r+i,pri) for i in CLUTTER_COLS]
    if not all(s.all() for _,s in flank):
        return None
    background=np.median(np.vstack([p for p,_ in flank]),axis=0)
    obs = np.maximum(center_power[0]-background,0.)
    if not np.any(obs>0):
        return None
    half = int(r.mean()<power.shape[2]/2)
    predicted_center = guide[half]
    xy_grid, px_grid = candidate_axis(lon,lat,center,t.mean(),lag,orbit,geod,geo_to_xyz,geo_to_map,speed_of_light)
    true_delay, wg = geometry(px_grid,t,lag,orbit,fc)
    freq_to_angle=speed_of_light/(2*fc*np.linalg.norm(orbit(t,1),axis=1))
    d=(wg-predicted_center)
    derivative=np.gradient(d,t,axis=1)
    pulse=np.linspace(-31.5*pri,31.5*pri,9)
    signed=(d[:,:,None]+derivative[:,:,None]*pulse)*freq_to_angle[None,:,None]
    x=np.interp(signed,angle,angular_gain,left=0.,right=0.)
    measured=np.average(x,axis=2,weights=np.hanning(len(pulse))**2)
    best,score = fit(obs,measured,slice(None))
    first,first_score = fit(obs,measured,slice(0,None,8))
    second,second_score = fit(obs,measured,slice(4,None,8))
    zero=len(SHIFTS)//2
    assert np.linalg.norm(xy_grid[zero]-xy)<.0005
    assert np.linalg.norm(xy_grid[best]-xy)<=1850
    if np.ptp(measured[best])>0:
        _,self_score = fit(measured[best],measured,slice(None))
        assert self_score[best]>1-1.e-12
    real = dict(group=group, shift_m=float(SHIFTS[best]), confidence=float(score[best]),
                correlation_gain=float(score[best]-score[zero]),
                split_shift_m=[float(SHIFTS[first]),float(SHIFTS[second])],
                split_correlation=[float(first_score[first]),float(second_score[second])],
                center_delay_change_m=float((true_delay[best,len(t)//2]-nominal[0,len(t)//2])*speed_of_light/2))
    real["passes"] = (abs(real["shift_m"])<=MAX_ACCEPT_SHIFT and real["confidence"]>=MIN_SCORE
                      and real["correlation_gain"]>=MIN_GAIN
                      and abs(SHIFTS[first]-SHIFTS[second])<=MAX_SPLIT_GAP
                      and max(abs(SHIFTS[first]-SHIFTS[best]),abs(SHIFTS[second]-SHIFTS[best]))<=MAX_SPLIT_GAP)
    return xy_grid[best],xy_grid[len(SHIFTS)-1-best],real,(xy_grid,score)


def apply(rows, suggestions, domains):
    ground = rows.copy()
    rejected = dict(outside=0, separation=0, moved=0)
    for i in sorted(suggestions):
        point=suggestions[i]
        if np.linalg.norm(ground[i,1:]-point)<=1.e-4:
            continue
        group = int(rows[i,0])
        if not domains[group].covers(Point(*point)):
            rejected["outside"]+=1
            continue
        distance=np.linalg.norm(ground[:,1:]-point,axis=1)
        distance[i]=np.inf
        if np.any(distance<240-1.e-5):
            rejected["separation"]+=1
            continue
        ground[i,1:]=point
        rejected["moved"]+=1
    return ground,rejected


def modify(project,data,work,locations,domains,orbit,clocks,carrier,angle,response):
    from projector import C,geometry
    from map_pass import geo
    geod=Geod(ellps="WGS84")
    map_to_geo=Transformer.from_crs(3035,4326,always_xy=True)
    geo_to_xyz=Transformer.from_crs(4979,4978,always_xy=True)
    geo_to_map=Transformer.from_crs(4326,3035,always_xy=True)

    scoped=locations["sea_background_anchored16"]
    rows=scoped["threshold"]
    assert len(rows)==75 and np.array_equal(rows[:56],scoped["56"]) and np.array_equal(rows[:13],scoped["13"])
    primary,estimate,inverse={}, {}, {}
    stats={}
    curves={}
    for g in sorted(domains):
        root=data/"october_echo_intake/private"
        raw=root if g==1 else root/"groups"/str(g)
        parent=data/"october_independent_pass/private"
        xml=next(x for x in sorted(parent.glob("official_xml/*/annotation_vv.xml"))
                 if x.parent.name[-4:]==sorted(p.stem[4:] for p in (parent/str(g)).glob("sea_*.npz"))[0])
        clock=read(raw/f"power_clock_{g}.json")
        packets=read(raw/"timing.json")
        config=geo(packets,xml,xml.parent/"manifest.safe")
        assert config["carrier_hz"]==carrier and clock["rank_swst_s"]==clocks[g]
        power=np.load(raw/f"power_{g}.npy",mmap_mode="r",allow_pickle=False)
        t=np.asarray(clock["centres_s"])
        guide,quality=anchor_centers(power[2:-2],t[2:-2],1/clock["pri_s"],
                                     work["groups"][str(g)]["official_absolute_rate_hz_s"])
        if guide is None:
            raise ValueError("Prior beam support could not be reproduced")
        assert quality==work["groups"][str(g)]["anchored"]
        full_guide=np.column_stack((2*guide[:,0]-guide[:,2],2*guide[:,0]-guide[:,1],guide,
                                   2*guide[:,-1]-guide[:,-2],2*guide[:,-1]-guide[:,-3]))
        for i in np.flatnonzero(rows[:,0]==g):
            outcome=fit_angles(rows[i,1:],g,(power,full_guide,t),angle,response,orbit,config,clock,
                               geo_to_xyz,geo_to_map,map_to_geo,geod,geometry,C)
            if outcome is None:
                continue
            guess,reverse,details,curve=outcome
            estimate[i],inverse[i]=guess,reverse
            stats[i]=details
            curves[i]=curve
            if details["passes"]:
                primary[i]=guess
    results={"original":rows}
    counts={"original":dict(moved=0,outside=0,separation=0)}
    for name,value in (("estimate_all",estimate),("reverse_control",inverse),("guarded",primary)):
        results[name],counts[name] = apply(rows,value,domains)
    metrics=[v for v in stats.values()]
    def q(key):
        y=np.array([v[key] for v in metrics])
        return np.quantile(y,[0,.25,.5,.75,1]).tolist() if len(y) else []
    summary=dict(input_alerts=len(rows),valid_profiles=len(stats),accepted_profiles=len(primary),
                 candidate_correction_m=q("shift_m"),candidate_center_delay_change_m=q("center_delay_change_m"),
                 fit_peak_correlation=q("confidence"),gain_over_no_correction=q("correlation_gain"),
                 geometry_rejections=counts,all_correction_rules_applied_in_source_order=True)
    diagnostics=(rows,curves,stats)
    return {name:{"13":a[:13],"56":a[:56],"threshold":a} for name,a in results.items()},summary,diagnostics


def diagnose(project,data,stage,diagnostics,domains,orbit,clocks,carrier):
    """Use held history only to ask whether the existing template supports the required move."""
    from associate import associate
    from physical import slope,make_site
    from scipy.optimize import linear_sum_assignment
    from score import collect,read_instrument,references

    original,curves,stats=diagnostics
    alerts=original[:13]
    inst=read_instrument(data/"october_focus_reference/private/matched_bursts.geojson",domains.keys())
    observed,crc,rows=collect(data/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip",[t for _,t in inst.values()])
    wgs=Transformer.from_crs(4326,3035,always_xy=True).transform
    ground,cohort=references(observed,inst,domains,wgs)
    old=read(project/"october_reference_scoring/results.json")
    assert crc==old["day_archive_crc32"] and rows==old["rows_streamed"] and cohort==old["cohort"]
    apparent={}
    for key,contacts in ground.items():
        apparent[key]={}
        for g,xy in contacts.items():
            epoch=inst[g][1]
            motion,_=slope(observed[key],epoch)
            assert motion is not None
            s=make_site(g,epoch,xy,motion[0],orbit,clocks[g],carrier)
            apparent[key][g]=s.project_delta(s.delta(s.en))
    keys=sorted(ground)
    checks={}
    zero=len(SHIFTS)//2
    for radius in (120,200,240):
        n,m=len(keys),len(alerts)
        costs=np.full((n,m+n),2*(n+1.),dtype=float)
        costs[:,m:]=n+1.
        for i,key in enumerate(keys):
            for g,xy in apparent[key].items():
                same=np.flatnonzero(alerts[:,0]==g)
                before=np.linalg.norm(alerts[same,1:]-xy,axis=1)
                supported=before<=radius
                costs[i,same[supported]]=before[supported]/radius
        rows,cols=linear_sum_assignment(costs)
        pairs=[(keys[i],j) for i,j in zip(rows,cols) if j<m and costs[i,j]<=1]
        assert len(pairs)==len(associate(alerts,apparent,radius)[0])
        gaps=[]
        for key,index in pairs:
            if index not in curves:
                continue
            g=int(alerts[index,0])
            grid,score=curves[index]
            distances=np.linalg.norm(grid-ground[key][g],axis=1)
            required=int(np.argmin(distances))
            gaps.append((float(distances[required]),float(score[required]-score[zero]),
                         float(score[required]-score[len(SHIFTS)-1-required]),float(SHIFTS[required])))
        visible=[g for g in gaps if g[0]<=240.]
        checks[str(radius)]=dict(apparent_matches=len(pairs),measured_profiles=len(gaps),
            ground_within_240m_of_any_1d_hypothesis=len(visible),
            required_location_score_above_zero=sum(g[1]>0 for g in visible),
            required_location_score_above_sign_reverse=sum(g[2]>0 for g in visible),
            median_required_minus_zero=float(np.median([g[1] for g in visible])) if visible else None,
            median_required_minus_sign_reverse=float(np.median([g[2] for g in visible])) if visible else None,
            median_abs_required_move_m=float(np.median([abs(g[3]) for g in visible])) if visible else None)
    details=list(stats.values())
    failures=dict(abs_shift_limit=sum(abs(a["shift_m"])>MAX_ACCEPT_SHIFT for a in details),
        correlation_floor=sum(a["confidence"]<MIN_SCORE for a in details),
        gain_floor=sum(a["correlation_gain"]<MIN_GAIN for a in details),
        split_disagreement=sum(abs(a["split_shift_m"][1]-a["split_shift_m"][0])>MAX_SPLIT_GAP for a in details),
        either_split_disagrees_with_full=sum(max(abs(x-a["shift_m"]) for x in a["split_shift_m"])>MAX_SPLIT_GAP for a in details))
    save(stage/"diagnostic.json",dict(analysis_after_outcome=True,match_basis="uncorrected_top_13_apparent_locations",
         label_used_for_model_or_output_change=False,formal_confirmation_scored=False,
         input_lock_sha256=sha256((stage/"lock.json").read_bytes()).hexdigest(),
         tested_profiles=len(details),overlapping_gate_failures=failures,known_targets=checks))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--diagnose",action="store_true",help="write a post-experiment diagnostic against existing AIS")
    args=p.parse_args()
    names=("lock.json","results.json")
    if not args.verify and any((HERE/name).exists() for name in names):
        raise FileExistsError("Existing correction calibration")
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(args.project)
    os.environ["SAR_RD_DATA_ROOT"] = str(args.data)
    sys.path.insert(0,str(args.project/"denmark_rd_blind_search"))
    with TemporaryDirectory(prefix="october_envelope_lock_",dir=args.data) as temp:
        stage=Path(temp)
        prior=stage/"source"
        prior.mkdir()
        angle,response,aux=aux_cal(args.project,args.data)
        places,masks,orbit,clocks,carrier=build(args.project,args.data,prior)
        payload=(prior/"lock.json").read_bytes()
        if payload!=(PRIOR/"lock.json").read_bytes():
            raise ValueError("Original seven-group candidate receipts changed")
        corrected,stats,diagnostics=modify(args.project,args.data,json.loads(payload),places,masks,orbit,clocks,carrier,angle,response)
        save(stage/"lock.json",dict(reference_used_in_mapping=False,formal_confirmation_scored=False,
             original_selection_lock_sha256=sha256(payload).hexdigest(), calibration=aux, fit=stats,
             protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()))
        print("Position changes locked before historical references.",flush=True)
        score_historical(args.project,args.data,stage,corrected,masks,orbit,clocks,carrier)
        validation=json.loads((stage/"results.json").read_bytes())["working_points"]["original"]
        official=read(PRIOR/"results.json")["working_points"]["sea_background_anchored16"]
        assert validation=={k:official[k] for k in ("13","56","threshold")}
        if args.diagnose:
            diagnose(args.project,args.data,stage,diagnostics,masks,orbit,clocks,carrier)
        if args.verify:
            proof={}
            for n in names:
                payload=(stage/n).read_bytes()
                if payload!=(HERE/n).read_bytes():
                    raise ValueError(f"Independent repeat differs: {n}")
                proof[n]=sha256(payload).hexdigest()
            save(HERE/"verification.json",dict(byte_exact=proof,formal_confirmation_scored=False))
        else:
            for n in names:
                (stage/n).replace(HERE/n)
        if args.diagnose:
            diag=stage/"diagnostic.json"
            target=HERE/diag.name
            if target.exists() and target.read_bytes()!=diag.read_bytes():
                raise ValueError("Independent diagnostic result differs")
            diag.replace(target)


if __name__=="__main__":
    main()
