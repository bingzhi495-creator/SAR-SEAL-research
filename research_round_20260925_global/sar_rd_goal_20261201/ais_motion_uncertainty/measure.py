"""Quantify motion and timing consistency for a fixed, historical, civilian cohort. Output only aggregates."""
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "october_motion_diagnostic"))
import physical

FMT = "%d/%m/%Y %H:%M:%S"
KNOT = 1852 / 3600
ARCHIVE = physical.DATA / "independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip"
FIELDS = ["# Timestamp", "Type of mobile", "Ship type", "MMSI", "Longitude", "Latitude",
          "SOG", "COG", "Heading"]
CATEGORIES = {"Fishing", "Tanker", "Cargo", "Passenger", "Tug"}
TZ = timezone.utc


def aggregate(vals):
    a = np.asarray(vals, dtype=float)
    if not a.size:
        return {"n": 0}
    assert np.isfinite(a).all()
    return dict(n=int(a.size), min=float(a.min()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max=float(a.max()))


def window(eligible, low, high):
    views = defaultdict(lambda: defaultdict(list))
    n = 0
    fmt = lambda t: datetime.fromtimestamp(t, TZ).strftime(FMT)
    with ZipFile(ARCHIVE) as archive:
        item, = [v for v in archive.infolist() if v.filename.lower().endswith(".csv")]
        with archive.open(item) as source:
            columns = pd.read_csv(source, nrows=0, encoding="utf-8-sig").columns.tolist()
        lower, upper = fmt(np.floor(low)), fmt(np.ceil(high))
        with archive.open(item) as source:
            for frame in pd.read_csv(source, dtype=str, keep_default_na=False, usecols=FIELDS,
                                     chunksize=160_000, encoding="utf-8-sig", encoding_errors="replace"):
                n += len(frame)
                mask = (frame["# Timestamp"].between(lower, upper)
                        & frame["Type of mobile"].isin(("Class A", "Class B"))
                        & frame["Ship type"].isin(CATEGORIES) & frame.MMSI.isin(eligible))
                for stamp, _, _, key, lon, lat, sog, cog, heading in frame.loc[mask, FIELDS].itertuples(index=False, name=None):
                    try:
                        lon, lat = float(lon), float(lat)
                    except ValueError:
                        continue
                    if -180 <= lon <= 180 and -90 <= lat <= 90:
                        moment = datetime.strptime(stamp, FMT).replace(tzinfo=TZ).timestamp()
                        views[key][moment].append(((lon, lat), sog, cog, heading))
    return views, dict(day_rows=n, crc32=f"{item.CRC:08x}", archive_columns=columns)


def observation(records):
    coords = {rec[0] for rec in records}
    def field(value, end):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if 0 <= value < end else None
    raw = [(field(s,102.2),field(c,360),field(h,360)) for _,s,c,h in records]
    statuses = {}
    values = {}
    for i,key in enumerate(("SOG","COG","heading")):
        measured = {row[i] for row in raw if row[i] is not None}
        values[key] = next(iter(measured)) if len(measured)==1 else None
        statuses[key] = "measured" if len(measured)==1 else ("missing_or_invalid" if not measured else "conflict")
    same_row = {(s,c) for s,c,_ in raw if s is not None and c is not None}
    vector = None
    if len(same_row)==1 and values["COG"] is not None and values["SOG"] is not None:
        s,c = next(iter(same_row))
        vector = KNOT * s * np.array([np.sin(np.radians(c)), np.cos(np.radians(c))])
    statuses["same_row_vector"] = ("measured" if vector is not None else
        ("conflict" if len(same_row)>1 or "conflict" in statuses.values() else "missing_or_invalid"))
    return dict(p=next(iter(coords)) if len(coords)==1 else None, v=vector, values=values, statuses=statuses)


def en(a, b):
    angle, _, d = physical.GEO.inv(*a, *b)
    return d*np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle))])


def forward(p, velocity, seconds):
    az = np.degrees(np.arctan2(*velocity))
    return physical.GEO.fwd(*p, az, seconds*np.linalg.norm(velocity))[:2]


def circular_error(a, b):
    return abs((a-b+180)%360-180)


def stats(contact):
    metrics = sorted(set().union(*(r["metrics"] for r in contact)))
    values = {name:aggregate([r["metrics"][name] for r in contact if name in r["metrics"]]) for name in metrics}
    endpoints = [e for c in contact for e in c["fields"]]
    fields = {}
    for key in ("SOG","COG","heading","same_row_vector"):
        summary = Counter(v[key] for v in endpoints)
        both = sum(all(v[key]=="measured" for v in c["fields"]) for c in contact)
        some = sum(any(v[key]=="measured" for v in c["fields"]) for c in contact)
        fields[key] = dict(endpoint_occurrences=len(endpoints),endpoint_measured=summary["measured"],
                           endpoint_conflicts=summary["conflict"],endpoint_missing_or_invalid=summary["missing_or_invalid"],
                           both_ends=both,one_only=some-both,neither=len(contact)-some)
    return dict(contacts=len(contact),distinct_members=len({r["vessel"] for r in contact}),fields=fields,metrics=values)


def read_diagnostic():
    refs, sites, _, qa = physical.read_historical()
    assert len(refs)==14 and sum(map(len,refs.values()))==16
    low = min(s.utc for rows in sites.values() for s in rows)-120
    high = max(s.utc for rows in sites.values() for s in rows)+120
    data, meta = window(set(refs),low,high)
    assert qa["accounted_day_rows"] == meta["day_rows"] and qa["historical_source_member_crc"]==meta["crc32"]
    assert len(data)==len(refs)
    contacts=[]
    hidden=[]
    scope_counts=Counter()
    endpoints={}
    for index,key in enumerate(sorted(refs)):
        records={t:observation(rows) for t,rows in data[key].items()}
        timeline=sorted(records)
        for j,t in enumerate(timeline):
            if not low<=t<=high:continue
            scope_counts["interior_timestamped_positions"]+=1
            if j==0 or j+1==len(timeline):
                scope_counts["no_neighbour_on_each_side"]+=1
                continue
            left,right=timeline[j-1],timeline[j+1]
            if max(t-left,right-t)>30:
                scope_counts["neighbour_beyond_30s"]+=1
                continue
            triplet=[records[v]["p"] for v in (left,t,right)]
            if any(v is None for v in triplet):
                scope_counts["conflicting_position"]+=1
                continue
            a,held,b=map(np.asarray,triplet)
            mid=a+(b-a)*((t-left)/(right-left))
            hidden.append((index,float(np.linalg.norm(en(mid,held))),right-left))
        for ordinal,s in enumerate(sorted(sites[key],key=lambda v:v.utc)):
            i=bisect_left(timeline,s.utc)
            left=timeline[i-1];right=timeline[i+1 if timeline[i]==s.utc else i]
            dt0,dt1=s.utc-left,right-s.utc
            assert min(dt0,dt1)>0 and max(dt0,dt1)<=30
            aa,bb=records[left],records[right]
            for t,v in ((left,aa),(right,bb)):endpoints[key,t]=v["statuses"]
            a,b=np.array(aa["p"]),np.array(bb["p"])
            w=dt0/(dt0+dt1)
            pos=a+(b-a)*w
            xy_roundtrip_error=np.linalg.norm(en(pos,s.ll))
            assert np.linalg.norm(physical.G2P.transform(*pos)-s.xy)<1e-6 and xy_roundtrip_error<.01
            vel=en(a,b)/(dt0+dt1)
            assert np.allclose(vel,s.en,atol=1e-8)
            az=np.degrees(np.arctan2(*vel))
            d=s.delta(vel)
            m=dict(left_seconds=dt0,right_seconds=dt1,gap_seconds=dt0+dt1,
                   original_along_equivalent_m=abs(d@s.along_en),endpoint_separation_m=np.linalg.norm(en(a,b)),
                   position_difference_speed_mps=np.linalg.norm(vel),projection_inverse_roundtrip_m=xy_roundtrip_error)
            predicted=[]
            for tag,obs,xy,dt in (("left",aa,a,dt0),("right",bb,b,-dt1)):
                v=obs["v"];f=obs["values"]
                if f["SOG"] is not None:m[tag+"_SOG_minus_difference_abs_mps"]=abs(f["SOG"]*KNOT-np.linalg.norm(vel))
                if f["COG"] is not None:m[tag+"_COG_minus_difference_abs_deg"]=circular_error(f["COG"],az)
                if f["heading"] is not None and f["COG"] is not None:
                    m[tag+"_heading_vs_COG_abs_deg"]=circular_error(f["heading"],f["COG"])
                if v is None:continue
                pred=forward(xy,v,dt);predicted.append(pred)
                m[tag+"_velocity_vector_difference_mps"]=np.linalg.norm(v-vel)
                m[tag+"_position_prediction_vs_linear_m"]=np.linalg.norm(en(pos,pred))
            if len(predicted)==2:
                representative=(1-w)*aa["v"]+w*bb["v"]
                m.update(reported_vs_position_vector_difference_mps=np.linalg.norm(representative-vel),
                         reported_speed_abs_difference_mps=abs(np.linalg.norm(representative)-np.linalg.norm(vel)),
                         reported_course_abs_difference_deg=circular_error(np.degrees(np.arctan2(*representative)),az),
                         reported_velocity_change_between_ends_mps=np.linalg.norm(aa["v"]-bb["v"]),
                         conditional_equivalent_along_difference_m=abs((s.delta(representative)-d)@s.along_en),
                         reported_implied_along_equivalent_m=abs(s.delta(representative)@s.along_en),
                         two_endpoint_predictions_separation_m=np.linalg.norm(en(*predicted)))
            contacts.append(dict(vessel=index,first=ordinal==0,fields=[aa["statuses"],bb["statuses"]],metrics=m))
    assert scope_counts["interior_timestamped_positions"]==len(hidden)+sum(scope_counts[k] for k in ("no_neighbour_on_each_side","neighbour_beyond_30s","conflicting_position"))
    assert len(contacts)==16 and len({n for n,_,_ in hidden})<=14
    count_by_member=[sum(int(v==n) for v,_,_ in hidden) for n in range(len(refs))]
    loo=dict(eligibility=dict(scope_counts),eligible_members=sum(v>0 for v in count_by_member),
             accepted_unique_timestamps=len(hidden),scored_per_member=aggregate(count_by_member),
             withheld_location_difference_m=aggregate([v for _,v,_ in hidden]),bracket_span_s=aggregate([d for _,_,d in hidden]),
             equal_member_median_m=aggregate([np.median([v for i,v,_ in hidden if i==n]) for n in range(len(refs)) if count_by_member[n]]))
    private=physical.DATA/HERE.name/"private";private.mkdir(parents=True,exist_ok=True)
    columns=dict(left_s="left_seconds",right_s="right_seconds",distance_m="endpoint_separation_m",along_equivalent_m="original_along_equivalent_m")
    data_cols={k:np.asarray([v["metrics"][field] for v in contacts]) for k,field in columns.items()}
    temp=private/"contacts.partial.npz"
    np.savez(temp,**data_cols,vessel_group=[c["vessel"] for c in contacts],first_contact=[c["first"] for c in contacts])
    temp.replace(private/"contacts.npz")
    unique_fields={k:dict(Counter(e[k] for e in endpoints.values())) for k in ("SOG","COG","heading","same_row_vector")}
    agg=dict(source=meta,date="2024-10-26",unique_eligible=14,all_contacts=stats(contacts),
             earliest_contact_per_member=stats([v for v in contacts if v["first"]]),
             unique_endpoint_timestamps_across_overlapping_contacts=len(endpoints),fields_unique_endpoints=unique_fields,
             local_withheld_timestamps=loo,unconditional_true_position_error_upper_bound_m=None,
             independent_absolute_ship_clock_latency_s=None,
             scope="Static offline archive. Same-row archived kinematics, no per-record transmit timestamp, accuracy bit or independent instantaneous survey; original alarm locations and model scores not read.")
    temp=HERE/"results.part";temp.write_text(json.dumps(agg,indent=2,allow_nan=False)+"\n",encoding="utf8");temp.replace(HERE/"results.json")


if __name__=="__main__":
    read_diagnostic()

