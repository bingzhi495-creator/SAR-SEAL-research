"""Use a second dataframe parser, corner polygons and sparse matching for the complete archive."""
from collections import defaultdict
from hashlib import sha256
import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely.geometry import Point,shape

from measure import HERE, DATA, SEARCH, OLD, REFERENCE, REFDATA, module_at, clocks, read, GATES
ind = module_at("first_january_independent", SEARCH/"verify.py")
from pyproj import Geod, Transformer

def admission(inside):
    ref=shape(read(REFDATA/"newark/common_geometry.geojson"))
    water_proj,water=ind.intake.water(ref)
    windows,full=clocks()
    first,last=list(windows["short_aperture"])[::2]
    ends=[v[1] for v in windows.values()]
    low=(min(ends).floor("s")-pd.Timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    high=(max(ends).floor("s")+pd.Timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    x0,y0,x1,y1=ref.bounds
    path=DATA/"20250123.csv.zst"
    kept=[];allrows=0
    for df in pd.read_csv(path,compression="zstd",chunksize=95000,dtype={"mmsi":str},usecols=["mmsi","longitude","latitude","base_date_time","vessel_type"]):
        allrows+=len(df)
        mask=df.base_date_time.between(low,high)&df.longitude.between(x0-.04,x1+.04)&df.latitude.between(y0-.04,y1+.04)
        kept.append(df[mask])
    df=pd.concat(kept)
    df["utc"]=pd.to_datetime(df.base_date_time,utc=True)
    df["kind"]=df.vessel_type.map(ind.old.navigation_class)
    groups={}
    for label,(_,mid,_) in windows.items():
        rules=["bracket30","bracket60","bracket120","direct_whole_aperture"]
        if label=="short_aperture":rules.append("direct_short_aperture")
        groups[label]={rule:[] for rule in rules}
        lo=mid.floor("s")-pd.Timedelta(seconds=180);hi=mid.floor("s")+pd.Timedelta(seconds=180)
        for _,g in df[df.utc.between(lo,hi)].groupby("mmsi"):
            if g.kind.nunique()!=1 or g.kind.iloc[0]=="unconfirmed":continue
            g=g.drop_duplicates(["kind","utc","latitude","longitude"]).sort_values("utc")
            if g.utc.duplicated().any():continue
            before=g[g.utc<mid];after=g[g.utc>=mid]
            for rule in rules:
                if rule.startswith("bracket"):
                    if not len(before) or not len(after):continue
                    a,b=before.iloc[-1],after.iloc[0]
                    left=(mid-a.utc).value;right=(b.utc-mid).value
                    if max(left,right)>int(rule[7:])*1e9:continue
                    xy=a[["longitude","latitude"]].to_numpy(float)*right/(left+right)+b[["longitude","latitude"]].to_numpy(float)*left/(left+right)
                else:
                    t0,t1=full if rule=="direct_whole_aperture" else (first,last)
                    hits=g[g.utc.between(t0,t1)]
                    if not len(hits):continue
                    xy=hits.iloc[np.argmin(np.abs(hits.utc-mid))][["longitude","latitude"]].to_numpy(float)
                if ref.covers(Point(xy)):
                    groups[label][rule].append((xy,water.covers(Point(water_proj(*xy))),inside(*xy)))
    return allrows,groups

def run():
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    expected=read(HERE/"results.json")
    a=Transformer.from_crs(4326,32618,always_xy=True)
    b=Transformer.from_crs(32618,4326,always_xy=True)
    count=0;cases=0;maxdelta=None;same_points=0;extensions=0
    with patch.object(ind.old,"LOCAL",OLD),patch.object(ind.old,"METER",a),patch.object(ind.old,"INVERSE",b):
        inside,area=ind.old.masks()
        old_rows,npre=ind.references(inside)
        n,new=admission(inside)
        assert n==expected["complete"]["complete_rows"] and npre==expected["prefix"]["complete_rows"]
        with np.load(OLD/"water_blind.npz") as arr:
            for clock,groups in new.items():
                legacy=old_rows["short" if clock=="short_aperture" else "full"]
                for rule,rows in groups.items():
                    for i,(scope,fn) in enumerate([("common_nominal",lambda w,s:True),("charted_water",lambda w,s:w),("searchable",lambda w,s:s),("searchable_and_charted",lambda w,s:w and s)]):
                        full=[p for p,w,s in rows if fn(w,s)]
                        old=[p for p,w,s in legacy[rule] if fn(w,s)]
                        case=expected["reference"][clock][rule][scope]
                        assert len(full)==case["complete"] and len(old)==case["prefix"]
                        cases+=1
                        if not old or not full:
                            extensions+=int(len(old)!=len(full));continue
                        # Compare the two point sets without needing an identifier or a row-order convention.
                        p=np.column_stack(a.transform(*np.array(old).T));q=np.column_stack(a.transform(*np.array(full).T))
                        d=cdist(p,q)
                        ii,jj=linear_sum_assignment(d);largest=float(d[ii,jj].max())
                        if case["retained"]==len(old) and case["retained_max_displacement_m"]<1.e-6:
                            assert largest<1.e-6
                            maxdelta=largest if maxdelta is None else max(maxdelta,largest)
                            same_points+=1
                        if len(old)!=len(full):extensions+=1
                    if clock=="short_aperture":
                        for arm in arr.files:
                            hits=ind.old.tally(arr[arm],full)
                            assert hits==[expected["short_aperture_matches"][rule][arm][str(g)] for g in GATES]
                            count+=len(hits)
    assert count==270 and cases==36
    frozen=sha256((OLD/"water_blind.npz").read_bytes()).hexdigest()
    assert frozen==expected["frozen_blind_sha256"]
    out=dict(verified_archive_rows=n,verified_prefix_rows=npre,complete_and_prefix_scope_counts=cases,
             all_original_nonempty_position_sets_have_independent_geometric_counterparts=same_points,max_geographic_roundoff_m=maxdelta,
             scope_counts_changed_independent=extensions,independent_matching_comparisons=count,mismatches=0,
             greedy_and_maximum_cardinality_agree_for_every_gate=True,original_positions_sha256=frozen,
             independent_eligible_cells=area["searchable_cells"],independent_full_cell_geodesic_area_km2=area["geodesic_search_km2"])
    (HERE/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    run()
