"""Score the frozen 2024-10-26 historical search. Publish anonymous counts only."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely import covers, from_wkb, points
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
TYPES = {"Cargo","Fishing","Passenger","Tanker","Tug"}
DATE = "2024-10-26"


def timestamp(value):
    date = datetime.fromisoformat(value.replace("Z","+00:00"))
    if date.tzinfo is None:
        raise ValueError("Raw instrument times need an explicit UTC offset")
    return date.timestamp()


def digest(filename):
    sha = hashlib.sha256()
    with filename.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            sha.update(block)
    return sha.hexdigest()


def read_manifest(path, local):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["uses_broadcast"] is False
    if "crs" in data:
        assert str(data["crs"]).upper() in ("EPSG:3035","3035")
    groups = data["groups"]
    assert len(groups) == len(set(groups)) and groups
    sources = {"blind_positions.npz"} | {f"domain_{g}.wkb" for g in groups}
    digests = data["private_file_commitments"]
    assert sources <= set(digests)
    for name in sources:
        assert digest(local/name) == digests[name], f"Blind input changed: {name}"
    domains = {g:from_wkb((local/f"domain_{g}.wkb").read_bytes()) for g in groups}
    assert all(p.is_valid and (p.is_empty or p.geom_type in ("Polygon","MultiPolygon")) for p in domains.values())
    area = unary_union(list(domains.values())).area/1e6
    assert np.isclose(area, data["combined_exposure_km2"], rtol=1e-6, atol=1e-5)
    with np.load(local/"blind_positions.npz", allow_pickle=False) as archive:
        assert set(archive.files) == set(data["methods"])
        methods = {k:archive[k].copy() for k in archive}
    for key, arr in methods.items():
        assert arr.ndim == 2 and arr.shape[1] == 3 and np.isfinite(arr).all()
        assert len(arr) == data["methods"][key]["alarms"]
        assert set(arr[:,0]).issubset(groups)
        for g in groups:
            sel = arr[arr[:,0]==g,1:]
            if len(sel):
                assert covers(domains[g],points(sel)).all()
        if len(arr) > 1:
            distances = cKDTree(arr[:,1:]).query(arr[:,1:],k=2)[0][:,1]
            assert distances.min() >= 240-1e-5, f"240 m suppression violation: {key}"
    return data, domains, methods, area


def read_instrument(path, groups):
    lookup = {}
    for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
        p=f["properties"]
        index=p["index"]
        if index not in groups:
            continue
        assert index not in lookup
        assert p["swath"] == "IW3" and p["raw_start"].startswith(DATE) and p["raw_end"].startswith(DATE)
        assert p["raw_end_basis"] == "last_measured_packet"
        first,last = timestamp(p["raw_start"]),timestamp(p["raw_end"])
        assert first < last
        geom=shape(f["geometry"])
        assert geom.is_valid and not geom.is_empty
        lookup[index]=(prep(geom),(first+last)/2)
    assert set(groups) == set(lookup)
    return lookup


def collect(archive, times):
    fmt="%d/%m/%Y %H:%M:%S"
    low=datetime.fromtimestamp(np.floor(min(times))-30,timezone.utc).strftime(fmt)
    high=datetime.fromtimestamp(np.ceil(max(times))+30,timezone.utc).strftime(fmt)
    columns=["# Timestamp","Type of mobile","MMSI","Ship type","Longitude","Latitude"]
    records=defaultdict(lambda:defaultdict(set))
    n = 0
    with ZipFile(archive) as z:
        name,=[s for s in z.namelist() if s.lower().endswith(".csv")]
        with z.open(name) as f:
            for block in pd.read_csv(f,usecols=columns,dtype=str,chunksize=160000,encoding="utf-8-sig",
                                     encoding_errors="replace",keep_default_na=False):
                n+=len(block)
                selected=block.loc[block["# Timestamp"].between(low,high) &
                                   block["Type of mobile"].isin(("Class A","Class B")) &
                                   block["Ship type"].isin(TYPES),columns]
                for time,_,ident,_,lon,lat in selected.itertuples(index=False,name=None):
                    if not ident:
                        continue
                    try:
                        x,y=float(lon),float(lat)
                    except ValueError:
                        continue
                    if -180 <= x <= 180 and -90 <= y <= 90:
                        t=datetime.strptime(time,fmt).replace(tzinfo=timezone.utc).timestamp()
                        records[ident][t].add((x,y))
        crc=z.getinfo(name).CRC
    series = {key:(sorted(timed),timed) for key,timed in records.items()}
    return series, f"{crc:08x}", n


def position(series, time):
    ordered, timed = series
    j=bisect_left(ordered,time)
    if j<len(ordered) and ordered[j]==time:
        a=b=time
    elif j and j<len(ordered):
        a,b=ordered[j-1:j+1]
        if max(time-a,b-time)>30:
            return None,False
    else:
        return None,False
    if len(timed[a])!=1 or len(timed[b])!=1:
        return None,True
    start=np.array(next(iter(timed[a])))
    end=np.array(next(iter(timed[b])))
    return (start if a==b else start+(end-start)*((time-a)/(b-a))),False


def references(tracks, instrument, domains, projector):
    nominal=set()
    held={}
    unresolved=Counter()
    counts={}
    for g,(footprint,t) in instrument.items():
        core=prep(domains[g])
        n_nominal=n_core=0
        for key,s in tracks.items():
            location,ambiguous=position(s,t)
            unresolved[g]+=int(ambiguous)
            if location is None or not footprint.covers(Point(*location)):
                continue
            nominal.add(key)
            n_nominal+=1
            xy=np.asarray(projector(*location))
            if core.covers(Point(*xy)):
                held.setdefault(key,{})[g]=xy
                n_core+=1
        counts[str(g)]=dict(nominal=n_nominal,actual=n_core)
    return held, dict(unique_inside_nominal=len(nominal),unique_inside_actual=len(held),
          excluded_outside_all_actual=len(nominal)-len(held),inside_actual_pairs=sum(len(v) for v in held.values()),
          unique_seen_in_multiple_actual=sum(len(v)>1 for v in held.values()),
          ambiguous_brackets_before_any_spatial_filter=sum(unresolved.values()), per_group=counts)


def match(alarms,refs,radius):
    n,m=len(refs),len(alarms)
    if not n or not m:
        return 0,None
    penalty=n+1
    cost=np.full((n,m+n),2.*penalty)
    cost[:,m:]=penalty
    for i,key in enumerate(sorted(refs)):
        for g,xy in refs[key].items():
            same=np.flatnonzero(alarms[:,0]==g)
            distance=np.linalg.norm(alarms[same,1:]-xy,axis=1)
            good=distance<=radius
            cost[i,same[good]]=distance[good]/radius
    r,c=linear_sum_assignment(cost)
    used=c<m
    d=cost[r[used],c[used]]
    assert np.all(d<=1)
    independent=maximum_bipartite_matching(csr_matrix(cost[:,:m]<=1),perm_type="column")
    assert np.count_nonzero(independent>=0)==len(d)
    return len(d),float(np.median(d)*radius) if len(d) else None


def evaluate(methods,refs,area):
    count=len(refs)
    output={}
    for name,alarms in methods.items():
        n=len(alarms)
        item=dict(alarms=n,alarms_per_1000_searched_km2=1000*n/area if area else None)
        for radius in (240,120):
            hits,median=match(alarms,refs,radius)
            item[f"within_{radius}m"]=dict(reference_matches=hits,unmatched_references=count-hits,
                  reference_match_fraction=hits/count if count else None,unassociated_alerts=n-hits,
                  median_match_distance_m=median)
        assert item["within_120m"]["reference_matches"]<=item["within_240m"]["reference_matches"]
        output[name]=item
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--blind-cache",type=Path,required=True)
    parser.add_argument("--geometry",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    args=parser.parse_args()
    meta,domains,methods,area=read_manifest(args.manifest,args.blind_cache)
    instrument=read_instrument(args.geometry,meta["groups"])
    sys.path.insert(0,str(HERE.parent/"tools_local"))
    from pyproj import Transformer
    projector=Transformer.from_crs(4326,3035,always_xy=True).transform
    tracks,crc,nrows=collect(args.archive,[t for _,t in instrument.values()])
    assert crc=="a288d678" and nrows==17972911
    refs,cohort=references(tracks,instrument,domains,projector)
    result=dict(date=DATE,blind_manifest_sha256=digest(args.manifest),day_archive_crc32=crc,
         rows_streamed=nrows,crs="EPSG:3035",searched_union_km2=area,cohort=cohort,
         methods=evaluate(methods,refs,area),true_precision=None,true_recall=None,true_false_alert_density=None,
         scope="Single historical passage, voluntary five-class broadcasts. Unassociated alerts have unresolved identity.")
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
