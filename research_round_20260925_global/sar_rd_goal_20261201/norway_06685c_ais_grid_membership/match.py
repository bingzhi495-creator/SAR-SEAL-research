"""Fixed-grid join of independently read anonymous Kystverket historic positions."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import requests
import shapely
from shapely.geometry import Point
from shapely.ops import transform,unary_union

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
LOCKED=BASE/"norway_06685c_focused_clock_water"
with patch.object(sys,"path",[str(LOCKED),*sys.path]):
    STUDY=runpy.run_path(str(LOCKED/"measure.py"))
import sources as src

KYST="https://kystdatahuset.kystverket.no/ws/api/ais/positions/within-bbox-time"
TO_WGS=STUDY["INVERSE"]
TO_GRID=STUDY["FORWARD"]
G=src.GROUPS


def check_utc(s):
    out=datetime.fromisoformat(s.replace("Z","+00:00"))
    if out.tzinfo is None:
        out=out.replace(tzinfo=timezone.utc)
    out=out.astimezone(timezone.utc)
    if out.date()!=src.SOURCE.EPOCH.date():
        raise ValueError("Provider row escaped the fixed query day")
    return (out-src.SOURCE.EPOCH).total_seconds()


def old_regions(d):
    paths={g:d/f"domain_{g}.wkb" for g in G}
    bodies={g:p.read_bytes() for g,p in paths.items()}
    domain={g:shapely.from_wkb(w) for g,w in bodies.items()}
    combined=unary_union(list(domain.values()))
    if not all(x.is_valid for x in domain.values()) or abs(combined.area/1e6-641.604291096447)>1e-8:
        raise ValueError("Historical reference scope fails the published development-area check")
    record=dict(historic_geometry_bytes={g:len(b) for g,b in bodies.items()},
                historic_regional_union_km2=combined.area/1e6)
    return domain, transform(TO_WGS.transform,combined.buffer(4000.)).envelope,record


def acquire(region):
    params={"bbox":",".join(f"{x:.5f}" for x in region.bounds),
            "start":"202403111541","end":"202403111546","minSpeed":0}
    for proxy in (False,True):
        try:
            with requests.Session() as s:
                s.trust_env=proxy
                s.auth=lambda req:req
                with s.post(KYST,json=params,headers={"Accept-Encoding":"identity"},stream=True,
                            allow_redirects=False,timeout=(8,16)) as r:
                    status=r.status_code
                    if status!=200:
                        continue
                    data=r.raw.read(95001,decode_content=True)
            break
        except requests.RequestException:
            status=None
    else:
        raise RuntimeError(f"Anonymous historic data did not return public HTTP 200: {status}")
    if not 0<len(data)<=95000:
        raise ValueError("Bounded anonymous historical response length failed")
    decoded=json.loads(data)
    if decoded.get("success") is not True:
        raise ValueError("Provider did not acknowledge the public historical query")
    track=defaultdict(lambda:defaultdict(set))
    for key,t,x,y,*unused in decoded["data"]:
        if not region.covers(Point(x,y)):
            raise ValueError("Provider returned a position outside the requested historic rectangle")
        track[key][check_utc(t)].add((x,y))
    if (len(decoded["data"]),len(track))!=(91,10):
        raise ValueError("Fresh historical provider counts differ from prior 91 points from 10 keys")
    return track, dict(url=KYST,method="POST",query=params,http=200,bytes=len(data),sha256=sha256(data).hexdigest(),
                       records=len(decoded["data"]),distinct_keys=len(track),
                       conflicting_timestamps=sum(len(x)>1 for t in track.values() for x in t.values()))


def interpolated(points,time,limit):
    left=[t for t in points if t<=time]
    right=[t for t in points if t>=time]
    if not left or not right:
        return None
    a,b=max(left),min(right)
    if len(points[a])!=1 or len(points[b])!=1 or max(time-a,b-time)>limit:
        return None
    x=np.asarray(next(iter(points[a])))
    y=np.asarray(next(iter(points[b])))
    coord=x if a==b else x+(time-a)/(b-a)*(y-x)
    e,n=TO_GRID.transform(*coord)
    return (e,n), max(time-a,b-time), b-a


def historic_keys(track,dom,headers):
    found={}
    for g in G:
        h,t,_,_=headers[g]
        old_t=t[0]+(len(t)-1)*h["pri"]/2
        found[g]={k for k,pts in track.items() if (v:=interpolated(pts,old_t,30.)) and dom[g].covers(Point(*v[0]))}
    union=set.union(*found.values())
    if len(union)!=4:
        raise ValueError("Fresh authorized data did not identify the four earlier in-scope keys")
    return found,union


def lock_geometry():
    with ThreadPoolExecutor(max_workers=7) as w:
        futures={f.__name__:w.submit(f) for f in (src.production,src.catalog,
                  src.prior["chart"],src.prior["geoid"],src.earth_orientation)}
        p={g:w.submit(src.packets,g) for g in G}
        answer={k:v.result() for k,v in futures.items()}
        answer["packets"]={g:v.result() for g,v in p.items()}
    return answer


def cells_and_times(data,prior):
    prod=data["production"]
    assert np.array_equal(prod["passes"][6],prior["exact_gain_edges_deg"]["6"])
    fo,ar=data["catalog"]
    z,m,cr=data["chart"]
    tile,ge=data["geoid"]
    eo,er=data["earth_orientation"]
    evidence=prod["receipts"]+ar+[cr,er]+ge
    ret={}
    for g in G:
        h,t,c,rs=data["packets"][g]
        old,sh=src.load_previous(f"signal_{g}.json")
        if sh!=prior["per_group"][str(g)]["numeric_full_acquisitions_prior_sha256"]:
            raise ValueError("Earlier waveform verification commitment changed")
        cfg=STUDY["configuration"](t,c,h,old["power_shape"][-1],prod,fo[g][1],eo)
        grids={}
        for size in (250,500):
            row,ms=STUDY["area"](g,size,fo[g][0],tile,(z,m),cfg,prod)
            if row["coverage"]!=prior["per_group"][str(g)]["grids"][str(size)]["coverage"]:
                raise ValueError("Exact frozen area rules or source counts do not reproduce")
            grids[size]=ms
            print("Replayed unchanged group",g,"grid",size,flush=True)
        ret[g]=dict(aperture=cfg,times=t,cells=grids,orbit=prod["orbit"],heights=tile)
        evidence+=rs
    for size in (250,500):
        a,b=[ret[g]["cells"][size]["focus_6_shared"] for g in G]
        known=prior["geography"][str(size)]["focus_6_shared"]
        if (len(a|b),len(a&b))!=(known["union_cells"],known["common_cells"]):
            raise ValueError("Geographic union against earlier study differs")
    return ret,evidence


def cell_at(pos,scale):
    return tuple(np.floor(np.asarray(pos)/scale).astype(int))


def fixed_cell_times(cell,scale,geo):
    """Recover the start published by the independent area algorithm for this exact cell."""
    i,j=cell
    lon,lat=TO_WGS.transform(i*scale+np.array([0,0,scale,scale]),
                             j*scale+np.array([0,scale,0,scale]))
    core=STUDY["CORE"]
    heights=core["altitude"](geo["heights"],lon,lat)
    xyz=src.GEO.xyz(np.asarray([lon.mean()]),np.asarray([lat.mean()]),np.asarray([heights.mean()]))
    times,axes,command,*_=geo["aperture"]
    guess,_=core["geometrical_starts"](geo["orbit"],xyz,times[0],axes[0][0],command["focus"])
    options=STUDY["STARTS"]
    s=int(options[np.argmin(abs(options-guess[0]))])
    t=geo["times"]
    a,b=t[s],t[s+63]
    return (a,(a+b)/2,b)


def aperture_membership(track,allkeys,prior_groups,geo,scale,limit):
    classes={}
    hits={}
    midpoint_hits={}
    earliest=[]
    reports=[]
    for g in G:
        info=geo[g]
        shared=info["cells"][scale]["focus_6_shared"]
        t=np.mean(info["times"][[0,-1]])
        hits[g]=set()
        midpoint_hits[g]=set()
        counts=defaultdict(int)
        for k in allkeys:
            middle=interpolated(track[k],t,limit)
            if middle is None:
                counts["group_midpoint_no_valid_bracket"]+=1
                continue
            c=cell_at(middle[0],scale)
            if c not in shared:
                counts["group_midpoint_ineligible_cell"]+=1
                continue
            midpoint_hits[g].add(k)
            a,m,b=fixed_cell_times(c,scale,info)
            looks=[interpolated(track[k],q,limit) for q in (a,m,b)]
            if any(x is None for x in looks):
                counts["exact_window_unbracketed"]+=1
            elif any(cell_at(x[0],scale)!=c for x in looks):
                counts["crosses_fixed_cell_over_window"]+=1
            else:
                hits[g].add(k)
                earliest.append(abs(m-t))
                reports.append((max(x[1] for x in looks),max(x[2] for x in looks)))
        counts["group_midpoint_member"]=len(midpoint_hits[g])
        counts["actual_window_same_cell_member"]=len(hits[g])
        counts["actual_window_members_previously_local_to_group"]=len(hits[g]&prior_groups[g])
        classes[g]=dict(counts)
    return dict(by_group=classes,
                midpoint_unique_union=len(set.union(*midpoint_hits.values())),
                actual_window_stable_unique_union=len(set.union(*hits.values())),
                actual_window_stable_unique_both_groups=len(set.intersection(*hits.values())),
                max_exact_window_center_from_group_midpoint_s=max(earliest,default=None),
                bracket_longer_side_max_s=max((x[0] for x in reports),default=None),
                bracket_duration_max_s=max((x[1] for x in reports),default=None))


def run(old):
    committed=(LOCKED/"audit.json").read_bytes()
    frozen=json.loads(committed)
    dom,query,d0=old_regions(old)
    with ThreadPoolExecutor(max_workers=2) as w:
        af=w.submit(acquire,query)
        sr=w.submit(lock_geometry)
        tracks,receipt=af.result()
        data=sr.result()
    past,keys=historic_keys(tracks,dom,data["packets"])
    maps,proof=cells_and_times(data,frozen)
    report={s:{l:aperture_membership(tracks,keys,past,maps,s,l) for l in (15,30,60)} for s in (250,500)}
    state=dict(executed=True,protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
               area_audit_sha256=sha256(committed).hexdigest(),old_development_domain=d0,
               independently_retrieved_historical_known_unique_count=len(keys),
               original_known_count_by_group={g:len(v) for g,v in past.items()},
               original_known_in_both=len(set.intersection(*past.values())),
               anonymous_public_ais_receipt=receipt,geometry_receipts=proof,
               ordinary_public_total_bytes=receipt["bytes"]+sum(v["bytes"] for v in proof),
               new_waveform_read_bytes=0,original_scope_frozen=True,nominal_membership_only=report,
               absolute_illumination_verified=False,complete_contemporaneous_vessel_population_known=False,
               new_detection_scores=None,individual_ship_positions_saved=False)
    (HERE/"audit.json").write_text(json.dumps(state,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(report,sort_keys=True),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("ordinary_historical_geometry",type=Path)
    run(arg.parse_args().ordinary_historical_geometry)
