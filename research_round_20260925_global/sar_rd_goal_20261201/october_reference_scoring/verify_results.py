"""Independently re-read the archived civil cohort and verify match cardinalities."""
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
from zipfile import ZipFile
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely import from_wkb
from shapely.ops import unary_union

from score import HERE, TYPES, digest, read_instrument
import sys
sys.path.insert(0,str(HERE.parent/"tools_local"))
from pyproj import Transformer


def cohort_from_file(archive, instrument, domains):
    cols=["# Timestamp","Type of mobile","Ship type","MMSI","Latitude","Longitude"]
    fmt="%d/%m/%Y %H:%M:%S"
    limits=[fn(t for _,t in instrument.values())+d for fn,d in [(min,-32),(max,32)]]
    limits=[datetime.fromtimestamp(t,timezone.utc).strftime(fmt) for t in limits]
    small=[]
    row_count=0
    with ZipFile(archive) as z:
        csvname,=[f for f in z.namelist() if f.lower().endswith(".csv")]
        with z.open(csvname) as f:
            for part in pd.read_csv(f,encoding="utf-8-sig",encoding_errors="replace",dtype=str,
                                    usecols=cols,keep_default_na=False,chunksize=240000):
                row_count+=len(part)
                ftime=part["# Timestamp"].between(*limits)
                small.append(part.loc[ftime & part["Type of mobile"].isin(["Class A","Class B"])
                                      & part["Ship type"].isin(TYPES),cols])
        crc=f"{z.getinfo(csvname).CRC:08x}"
    table=pd.concat(small,ignore_index=True)
    table["stamp"]=pd.to_datetime(table["# Timestamp"],format=fmt,utc=True).astype("int64")/1e9
    table["Latitude"]=pd.to_numeric(table["Latitude"],errors="coerce")
    table["Longitude"]=pd.to_numeric(table["Longitude"],errors="coerce")
    table=table.loc[table["Latitude"].between(-90,90) & table["Longitude"].between(-180,180)
                    & table["MMSI"].ne(""),["stamp","MMSI","Latitude","Longitude"]].drop_duplicates()
    projected=Transformer.from_crs(4326,3035,always_xy=True)
    nominal=set(); kept=defaultdict(dict); per_group={}; ambiguities=0
    for g,(foot,t) in instrument.items():
        local=table[table.stamp.between(t-30,t+30)]
        left=local[local.stamp<=t].copy()
        right=local[local.stamp>=t].copy()
        left=left[left.stamp.eq(left.groupby("MMSI").stamp.transform("max"))]
        right=right[right.stamp.eq(right.groupby("MMSI").stamp.transform("min"))]
        overlap=set(left.MMSI) & set(right.MMSI)
        ambiguous=set(left[left.MMSI.duplicated()].MMSI) | set(right[right.MMSI.duplicated()].MMSI)
        ambiguities+=len(overlap & ambiguous)
        paired=left[~left.MMSI.isin(ambiguous)].merge(right[~right.MMSI.isin(ambiguous)],on="MMSI",
                                                       suffixes=("_a","_b"),validate="one_to_one")
        duration=(paired.stamp_b-paired.stamp_a).to_numpy()
        w=np.divide(t-paired.stamp_a.to_numpy(),duration,out=np.zeros(len(paired)),where=duration>0)
        lon=(1.-w)*paired.Longitude_a+w*paired.Longitude_b
        lat=(1.-w)*paired.Latitude_a+w*paired.Latitude_b
        nom=actual=0
        for key,x,y in zip(paired.MMSI,lon,lat):
            if foot.covers(Point(x,y)):
                nom+=1;nominal.add(key)
                xy=projected.transform(x,y)
                if domains[g].covers(Point(*xy)):
                    actual+=1;kept[key][g]=xy
        per_group[str(g)]={"nominal":nom,"actual":actual}
    return kept,len(nominal),per_group,ambiguities,crc,row_count


def augmenting_paths(alarms, refs, radius):
    # Build a new sparse graph per tolerance from local k-d trees. Assign each
    # alarm via a separate augmenting-path implementation that ignores distances.
    adjacency=defaultdict(set)
    for group in np.unique(alarms[:,0]):
        select=np.flatnonzero(alarms[:,0]==group)
        tree=cKDTree(alarms[select,1:])
        for ident,by_group in refs.items():
            if group in by_group:
                adjacency[ident].update(select[tree.query_ball_point(by_group[group],radius)].tolist())
    owner={}
    def assign(ident,visited):
        for alarm in adjacency[ident]:
            if alarm in visited:
                continue
            visited.add(alarm)
            if alarm not in owner or assign(owner[alarm],visited):
                owner[alarm]=ident
                return True
        return False
    return sum(assign(key,set()) for key in refs)


def main():
    p=argparse.ArgumentParser()
    for flag in ("manifest","blind-cache","geometry","archive"):
        p.add_argument("--"+flag,required=True,type=Path)
    a=p.parse_args()
    prior=json.loads((HERE/"results.json").read_text())
    manifest=json.loads(a.manifest.read_text())
    assert digest(a.manifest)==prior["blind_manifest_sha256"]
    domains={g:from_wkb((a.blind_cache/f"domain_{g}.wkb").read_bytes()) for g in manifest["groups"]}
    assert all(digest(a.blind_cache/f"domain_{g}.wkb")==manifest["private_file_commitments"][f"domain_{g}.wkb"]
               for g in domains)
    assert abs(unary_union(list(domains.values())).area/1e6-prior["searched_union_km2"])<1e-8
    instrument=read_instrument(a.geometry,manifest["groups"])
    refs,nom,n_groups,conflicts,crc,nrows=cohort_from_file(a.archive,instrument,domains)
    s=prior["cohort"]
    assert s["unique_inside_nominal"]==nom and s["unique_inside_actual"]==len(refs)
    assert s["per_group"]==n_groups and s["ambiguous_brackets_before_any_spatial_filter"]==conflicts
    assert s["inside_actual_pairs"]==sum(len(v) for v in refs.values())
    assert s["unique_seen_in_multiple_actual"]==sum(len(v)>1 for v in refs.values())
    assert crc==prior["day_archive_crc32"] and nrows==prior["rows_streamed"]
    total=0
    archive=a.blind_cache/"blind_positions.npz"
    assert digest(archive)==manifest["private_file_commitments"][archive.name]
    with np.load(archive,allow_pickle=False) as alarms:
        for name,v in prior["methods"].items():
            axy=alarms[name]
            for radius in (120,240):
                matched=augmenting_paths(axy,refs,radius)
                item=v[f"within_{radius}m"]
                assert matched==item["reference_matches"]
                assert matched+item["unassociated_alerts"]==len(axy)
                assert matched+item["unmatched_references"]==len(refs)
                total+=1
    checks=dict(official_archive_streamed_again=True,member_crc32=crc,same_cohort_two_implementations=True,
            independently_recovered_distinct_references=len(refs),all_groups_actual_counts_checked=True,
            independent_matcher="group-specific KD trees and augmenting paths",
            methods_checked=len(prior["methods"]),method_tolerance_pairs_checked=total,conservation_checks=True,
            nominal_and_searched_areas_distinguished=True,unassociated_status="unresolved")
    (HERE/"verification.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
