"""Independent one-scan cross-check against the ordinary archived CSV; emits summary discrepancies only."""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
import csv
import json
import os
import sys

import numpy as np
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
BASE = Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
sys.path.insert(0,str(ROOT/"october_reference_scoring"))
from score import read_instrument


def delta(ll0,ll1):
    # Midpoint tangent ellipsoid approximation; independent of Geod.inv.
    rad=np.radians(np.array(ll1)-ll0)
    phi=np.radians((ll0[1]+ll1[1])/2)
    f=1/298.257223563
    e2=f*(2-f)
    w=1-e2*np.sin(phi)**2
    return rad*np.array([6378137*np.cos(phi)/np.sqrt(w),6378137*(1-e2)/w**1.5])


def estimate(field,lim):
    try: x=float(field)
    except ValueError: return None
    return x if 0<=x<lim else None


def main():
    result=json.loads((HERE/"results.json").read_bytes())
    lock=json.loads((ROOT/"october_independent_pass/blind.json").read_bytes())
    official=BASE/"october_focus_reference/private/matched_bursts.geojson"
    middle=read_instrument(official,lock['groups'])
    domains={k:from_wkb((BASE/f"october_independent_pass/private/domain_{k}.wkb").read_bytes()) for k in middle}
    ts=[t for _,t in middle.values()]
    low,high=min(ts)-120,max(ts)+120
    fmt="%d/%m/%Y %H:%M:%S"
    rel=lambda t:datetime.fromtimestamp(t,timezone.utc).strftime(fmt)
    tick={rel(t):t for t in np.arange(np.floor(low),np.ceil(high)+1)}
    tracks=defaultdict(lambda:defaultdict(list))
    with ZipFile(BASE/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip") as z:
        name,=[n for n in z.namelist() if n.endswith(".csv")]
        with z.open(name) as f:
            header=next(csv.reader([f.readline().decode("utf-8-sig")]))
            index={n:header.index(n) for n in ("# Timestamp","MMSI","Type of mobile","Ship type","Longitude","Latitude","SOG","COG","Heading")}
            left,right=rel(np.floor(low)).encode(),rel(np.ceil(high)).encode()
            # Only parse full records within the predeclared small time interval.
            for line in f:
                if not left<=line[:19]<=right:continue
                row=next(csv.reader([line.decode("utf8",errors="replace")]))
                def get(k):return row[index[k]]
                if get("Type of mobile") not in ("Class A","Class B") or get("Ship type") not in ("Cargo","Tanker","Passenger","Tug","Fishing"):continue
                if not get("MMSI"):continue
                try:pt=tuple(map(float,(get("Longitude"),get("Latitude"))))
                except ValueError:continue
                if not (-180<=pt[0]<=180 and -90<=pt[1]<=90):continue
                tracks[get("MMSI")][tick[get("# Timestamp")]].append((pt,estimate(get("SOG"),102.2),estimate(get("COG"),360),estimate(get("Heading"),360)))
    proj=Transformer.from_crs(4326,3035,always_xy=True)
    member={}
    onlypos=lambda table,t:{r[0] for r in table[t]}
    for key,table in tracks.items():
        stamps=np.array(sorted(table))
        for g,(boundary,t) in middle.items():
            prev=stamps[stamps<t];aft=stamps[stamps>t]
            if not len(prev) or not len(aft):continue
            a=prev[-1];b=aft[0]
            if max(t-a,b-t)>30 or len(onlypos(table,a))!=1 or len(onlypos(table,b))!=1:continue
            p=np.array(next(iter(onlypos(table,a))));q=np.array(next(iter(onlypos(table,b))))
            w=(t-a)/(b-a);f=p+(q-p)*w
            if boundary.covers(Point(*f)) and domains[g].covers(Point(*proj.transform(*f))):
                member.setdefault(key,[]).append((t,a,b,w))
    assert len(member)==14 and sum(map(len,member.values()))==16
    errs={False:[],True:[]}
    hidden=[];coverage=[]
    for key,obs in member.items():
        table=tracks[key];tim=sorted(table)
        for i,(t,a,b,w) in enumerate(sorted(obs)):
            p=next(iter(onlypos(table,a)));q=next(iter(onlypos(table,b)))
            v=delta(p,q)/(b-a)
            d=[]
            for stamp in (a,b):
                vals=table[stamp]
                d.append({tuple(row[1:3]) for row in vals if row[1] is not None and row[2] is not None})
            if all(len(vv)==1 for vv in d):
                polar=np.asarray([next(iter(vv)) for vv in d]);c=np.radians(polar[:,1])
                vec=polar[:,0,None]*(1852/3600)*np.column_stack([np.sin(c),np.cos(c)])
                err=np.linalg.norm(np.average(vec,axis=0,weights=[1-w,w])-v)
                errs[False].append(err)
                if i==0:errs[True].append(err)
        cur=[]
        for a,t,b in zip(tim,tim[1:],tim[2:]):
            if not low<=t<=high or max(t-a,b-t)>30 or any(len(onlypos(table,s))!=1 for s in (a,t,b)):continue
            p,actual,q=[np.array(next(iter(onlypos(table,s)))) for s in (a,t,b)]
            cur.append(np.linalg.norm(delta(p+(q-p)*(t-a)/(b-a),actual)))
        hidden+=cur;coverage.append(len(cur))
    differences={}
    for first,k in ((False,"all_contacts"),(True,"earliest_contact_per_member")):
        target=result[k]["metrics"]["reported_vs_position_vector_difference_mps"]
        e=errs[first]
        assert len(e)==target['n']
        gap=max(abs(float(np.percentile(e,p))-target[j]) for p,j in ((0,"min"),(50,"median"),(95,"p95"),(100,"max")))
        assert gap<0.001
        differences[k]=gap
    local=result['local_withheld_timestamps']
    assert len(hidden)==local['accepted_unique_timestamps'] and sum(v>0 for v in coverage)==local['eligible_members']
    pos_gap=max(abs(float(np.percentile(hidden,p))-local['withheld_location_difference_m'][j]) for p,j in ((0,"min"),(50,"median"),(95,"p95"),(100,"max")))
    assert pos_gap<0.002
    out=dict(eligible_unique_members=len(member),signal_contacts=sum(map(len,member.values())),
             independent_decoder="Filtered CSV lines with standard csv reader; independently reconstructed endpoint joins and domains",
             independent_distance="Midpoint WGS84 meridional and transverse curvature radii",
             maximum_summary_vector_difference_mps=differences,local_held_out_measurements=len(hidden),
             maximum_summary_internal_position_difference_m=pos_gap)
    bounds=json.loads((HERE/"bounds.json").read_bytes())
    archived=json.loads((HERE.parent/"october_motion_diagnostic/results.json").read_bytes())
    largest=bounds["scenarios"]["V30_e100"]["all_contacts"]["conditional_radius_m_min_q25_median_q75_max"][-1]
    comparison={}
    for arm in ("cnn_low","classic_low"):
        original=archived["stationary"]["results"][arm]["all_eligible_speed"]["median_fixed_candidate_along_abs_m"]
        comparison[arm]=dict(original_median_abs_along_m=original,
                             lower_bound_median_remaining_m_if_position_only=max(0,original-largest))
    out["comparison_to_prior_report"]=dict(largest_registered_scenario_max_m=largest,
        held_fixed="Original alarm, original reference contact and orbit direction. Median of absolute projection residuals can shrink by at most a uniform norm bound.",
        sources="bounds.json V30_e100; october_motion_diagnostic/results.json anonymous stationary fixed-candidate aggregates",
        original_56_alarm_arms=comparison)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

