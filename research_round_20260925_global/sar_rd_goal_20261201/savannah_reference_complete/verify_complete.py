"""Verify all complete-day denominators using pandas, published clock epochs and the locked cell union."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point,shape
from shapely.ops import transform
import shapely

from archive import HERE,BASE,DATA
sys.path.insert(0,str(HERE.parent/"savannah_repeat_search"))
import score as earlier
from verify_reference import navigation_class

R=HERE.parent/"independent_us_port_reference"
read=lambda p:json.loads(p.read_bytes())


def run():
    expected=read(HERE/"counts.json")
    source=read(R/"radar_supplement.json")
    start=pd.Timestamp(source["start_utc"])
    full=[start+pd.Timedelta(seconds=d) for d in source["tx_first_last_s"]]
    epochs={"full_aperture":(full[0],full[0]+(full[1]-full[0])/2,full[1])}
    for label,t in read(HERE.parent/"savannah_time_alignment/timing.json")["windows"].items():
        epochs[label]=tuple(pd.Timestamp(v) for v in t["first_mid_last_utc"])
    a=min(t[1].floor("s") for t in epochs.values())-pd.Timedelta(seconds=180)
    b=max(t[1].floor("s") for t in epochs.values())+pd.Timedelta(seconds=180)
    geo=shape(read(BASE/R.name/"savannah/newark/common_geometry.geojson"))
    x0,y0,x1,y1=geo.bounds
    rows=0;time_rows=0;parts=[]
    for chunk in pd.read_csv(DATA/"20250112.csv.zst",compression="zstd",chunksize=80000,
                    usecols=["mmsi","base_date_time","longitude","latitude","vessel_type"],dtype={"mmsi":str}):
        rows+=len(chunk)
        t=chunk.base_date_time.between(a.strftime("%Y-%m-%d %H:%M:%S"),b.strftime("%Y-%m-%d %H:%M:%S"))
        time_rows+=int(t.sum())
        use=t & chunk.longitude.between(x0-.04,x1+.04) & chunk.latitude.between(y0-.04,y1+.04)
        parts.append(chunk[use])
    df=pd.concat(parts,ignore_index=True);df["t"]=pd.to_datetime(df.base_date_time,utc=True);df["label"]=df.vessel_type.map(navigation_class)
    checked=expected["complete_day"]
    assert (rows,time_rows,len(df),df.mmsi.nunique())==(checked["complete_rows"],checked["union_of_time_windows_rows"],checked["padded_local_union_rows"],checked["padded_local_unique_stream_keys"])
    meters=Transformer.from_crs(4326,5070,always_xy=True)
    water=earlier.hydro(transform(meters.transform,shapely.segmentize(geo,.0001)),meters.transform)
    old=earlier.previous;old.HERE=HERE.parent/"savannah_repeat_search";old.DATA=BASE/"savannah_repeat_search";old.LOCKS={17:("","blind.json",earlier.LOCK)}
    with np.load(BASE/"savannah_repeat_search/plane_cache.npz") as g:
        _,domain,_,_,_=old.mesh(17,32617,(g["xyz"],g["basis"],float(g["spacing"])))
    utm=Transformer.from_crs(4326,32617,always_xy=True)
    tests=0
    checked_prior_sets=0
    prior_difference_m=0.
    saved_full=np.load(DATA/"anonymous_complete_searchable.npz",allow_pickle=False)
    for clock,(first,mid,last) in epochs.items():
        daily=df[df.t.between(mid.floor("s")-pd.Timedelta(seconds=180),mid.floor("s")+pd.Timedelta(seconds=180))]
        rules=expected["windows"][clock]["reference_by_rule"]
        cnt={rule:[0]*4 for rule in rules}
        for _,tr in daily.groupby("mmsi"):
            if tr.label.nunique()!=1 or tr.label.iloc[0]=="unconfirmed":continue
            tr=tr.drop_duplicates(["t","longitude","latitude","label"]).sort_values("t")
            if tr.t.duplicated().any():continue
            left=tr[tr.t<mid];right=tr[tr.t>=mid]
            for rule in rules:
                if rule.startswith("bracket"):
                    if not len(left) or not len(right):continue
                    l,r=left.iloc[-1],right.iloc[0]
                    if max(mid-l.t,r.t-mid)>pd.Timedelta(seconds=int(rule[7:])):continue
                    alpha=(mid-l.t)/(r.t-l.t)
                    xy=np.array([l.longitude,l.latitude])*(1-alpha)+np.array([r.longitude,r.latitude])*alpha
                else:
                    low,high=(first,last) if rule=="direct_short_aperture" else full
                    v=tr[tr.t.between(low,high)]
                    if not len(v):continue
                    row=v.loc[(v.t-mid).abs().idxmin()]
                    xy=(row.longitude,row.latitude)
                if not geo.covers(Point(xy)):continue
                w=water.covers(Point(meters.transform(*xy)));s=domain.covers(Point(utm.transform(*xy)))
                cnt[rule]=np.add(cnt[rule],np.asarray([True,w,s,w and s],dtype=int)).tolist()
        for rule,values in cnt.items():
            for scope,v in zip(("common_nominal","charted_water","searchable","searchable_and_charted"),values):
                assert v==rules[rule][scope]["complete"]
                tests+=1
        times=np.asarray([s.timestamp() for s in (first,mid,last)])
        old_roster,_,_=earlier.local_references(times,[s.timestamp() for s in full])
        for rule in rules:
            legacy=[pt for pt,_ in old_roster[rule] if domain.covers(Point(utm.transform(*pt)))]
            left=np.array(sorted(map(tuple,legacy))).reshape(-1,2)
            right=np.array(sorted(map(tuple,saved_full[clock+"__"+rule]))).reshape(-1,2)
            assert left.shape==right.shape
            if len(left):
                x0,y0=utm.transform(*left.T);x1,y1=utm.transform(*right.T)
                prior_difference_m=max(prior_difference_m,float(np.max(np.hypot(x0-x1,y0-y1))))
            checked_prior_sets+=1
    saved_full.close()
    assert prior_difference_m<.000001
    out=dict(complete_day_rows=rows,all_complete_scope_counts_reproduced=tests,regional_time_rows_in_union=len(df),
             original_four_locked_alarm_hashes_verified=all(sha256((BASE/"savannah_time_alignment"/n/"water_blind.npz").read_bytes()).hexdigest()==r["positions_sha256"] for n,r in read(HERE.parent/"savannah_time_alignment/lock.json")["windows"].items()),
             legacy_position_sets_vs_complete_query=checked_prior_sets,
             max_legacy_vs_new_query_position_difference_m=prior_difference_m,
             matching_performed=False)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":run()

