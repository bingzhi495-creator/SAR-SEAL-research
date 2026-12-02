"""Pair independently identified anonymous historical references with two sealed harbor searches."""
from collections import defaultdict
from datetime import datetime,timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from shapely.geometry import Point

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/HERE.name
sys.path.insert(0,str(HERE.parent/"public_phase_catalogue_followup"))
import coincidence as source
from pyproj import Geod,Transformer

CLOCK="2024-11-28T02:43:04.121026+00:00"
GATES=(20,50,120)
LOCKS={18:("utm18","blind_utm18.json","3c861d42fce509e2705f0353f721369171afc43ed03d5cdc3eac54ac0111244d"),
       17:("","blind.json","a20b87fb798bd05cd83b892de276d515cbba495d05f43e2e27f2ef4c0294783e")}
GEOD=Geod(ellps="WGS84")


def project(arr,src,dest):
    trans=Transformer.from_crs(src,dest,always_xy=True)
    return np.stack(trans.transform(*np.moveaxis(arr,-1,0))[:2],axis=-1)


def refs(mid):
    geo=shapely.from_geojson((source.CACHE/"newark/common_geometry.geojson").read_text())
    cvt,wet=source.chart(geo)
    t=mid.timestamp();lo=(mid-timedelta(seconds=125)).strftime("%Y-%m-%dT%H:%M:%S")
    hi=(mid+timedelta(seconds=125)).strftime("%Y-%m-%dT%H:%M:%S")
    west,south,east,north=geo.bounds;records=defaultdict(list);total=0
    with ZipFile(source.archive()) as z:
        member,=z.infolist()
        assert member.filename=="AIS_2024_11_28.csv" and member.CRC==0x4bfcb470
        with z.open(member) as f:
            for part in pd.read_csv(f,usecols=["MMSI","BaseDateTime","LON","LAT","VesselType"],chunksize=190000):
                total+=len(part)
                mask=part.BaseDateTime.between(lo,hi)&part.LON.between(west-.025,east+.025)&part.LAT.between(south-.025,north+.025)
                for ident,ts,x,y,typ in part.loc[mask,["MMSI","BaseDateTime","LON","LAT","VesselType"]].itertuples(index=False,name=None):
                    if pd.notna(ident):
                        cat=source.category(int(typ)) if pd.notna(typ) else "unconfirmed"
                        records[ident].append((datetime.fromisoformat(ts+"+00:00").timestamp(),(x,y),cat))
    groups={n:[] for n in (30,60,120)}
    for rows in records.values():
        types={c for _,_,c in rows}
        if len(types)!=1 or "unconfirmed" in types:continue
        slots=defaultdict(set)
        for tm,xy,_ in rows:slots[tm].add(xy)
        if any(len(x)!=1 for x in slots.values()):continue
        times=np.array(sorted(slots));idx=times.searchsorted(t)
        if idx==0 or idx==len(times):continue
        first,last=times[idx-1:idx+1]
        a=np.asarray(next(iter(slots[first])));b=np.asarray(next(iter(slots[last])))
        at=a+(b-a)*(t-first)/(last-first)
        if not geo.covers(Point(at)):continue
        wet_point=wet.covers(Point(*cvt(*at)))
        legacy=np.interp(t,[first,last],[a[0],b[0]]),np.interp(t,[first,last],[a[1],b[1]])
        assert np.allclose(legacy,at,rtol=0.,atol=2e-13)
        for n,items in groups.items():
            if max(t-first,last-t)<=n:items.append((at,wet_point,t-first,last-t))
    assert total==8266527
    return groups


def mesh(zone,crs,plane):
    xyz,basis,spacing=plane
    path,receipt_name,digest=LOCKS[zone]
    receipt=json.loads((HERE/receipt_name).read_bytes())
    loc=DATA/path
    assert receipt["frozen_no_labels"] and receipt["coordinate_projection"]==f"EPSG:{crs}"
    assert digest==receipt["positions_sha256"]==sha256((loc/"water_blind.npz").read_bytes()).hexdigest()
    with np.load(loc/"water_domain.npz") as z:
        mask=z["scoreable"]
        centers=np.stack((z["center_x"],z["center_y"]),axis=-1)
        assert np.all(~mask|z["water"])
    abs_delta=np.linalg.norm(centers-project(xyz,4978,crs),axis=-1)
    assert abs_delta.max()<1e-6 and mask.sum()==receipt["n_water_centres_with_36_background"]
    i,j=np.indices(np.array(mask.shape)+1)
    half=xyz[0,0]+((i[...,None]-.5)*basis[1]+(j[...,None]-.5)*basis[0])*spacing
    vertices=project(half,4978,crs)
    r,c=np.nonzero(mask)
    def corners(nodes):
        return np.stack([nodes[r,c],nodes[r+1,c],nodes[r+1,c+1],nodes[r,c+1]],axis=1)
    poly=shapely.polygons(corners(vertices))
    domain=shapely.coverage_union_all(poly)
    assert domain.is_valid and abs(domain.area-shapely.area(poly).sum())<.0002
    assert np.all(shapely.intersects_xy(domain,*centers[mask].T))
    # Independent earth-surface area: four corner longitudes/latitudes per physical cell.
    lonlat=corners(project(half,4978,4326))
    geoarea=sum(abs(GEOD.polygon_area_perimeter(*piece.T)[0]) for piece in lonlat)
    fields={};selected={};tree=cKDTree(centers[mask])
    with np.load(loc/"water_blind.npz") as z:
        for arm in z.files:
            model,budget=arm.split("__");arr=z[arm]
            assert len(arr)==receipt["alarms"][model][budget] and arr.shape[1]==3 and np.isfinite(arr).all()
            assert np.all(np.diff(arr[:,0])<=0)
            dist,idx=tree.query(arr[:,1:])
            assert np.all(dist<1e-6) and len(np.unique(idx))==len(idx)
            fields[arm]=arr[:,1:];selected[arm]=set(np.atleast_1d(idx).tolist())
    notes=dict(positions_sha256=digest,scoreable_cells=int(mask.sum()),nominal_common_plane_km2=mask.sum()*spacing**2/1e6,
               projected_union_km2=domain.area/1e6,independent_sum_wgs84_geodesic_cells_km2=geoarea/1e6,
               maximum_center_disagreement_m=float(abs_delta.max()),
               counts_after_120m_suppression={k:v["after_fixed_120m_deduplication"] for k,v in receipt["alarms"].items()})
    return mask,domain,fields,selected,notes


def counts(distances,gate):
    n,m=distances.shape
    hit=0
    if n and m:
        ok=distances<=gate
        a,b=linear_sum_assignment(np.where(ok,distances,(min(n,m)+1)*(gate+1)))
        hit=int(ok[a,b].sum())
        assert hit==int((maximum_bipartite_matching(csr_matrix(ok),perm_type="column")>=0).sum())
    return dict(references=n,alarms=m,matched=hit,missed=n-hit,unassociated=m-hit,
                fraction_of_admitted_references=hit/n if n else None)


def run():
    reg=json.loads((HERE/"plane.json").read_bytes())
    assert reg["first_mid_last_transmit_utc"][1]==CLOCK and reg["input_pulses"]==64
    with np.load(DATA/"plane_cache.npz") as z:
        plane=(z["xyz"],z["basis"],float(z["spacing"]))
    cases={key:mesh(key,32600+key,plane) for key in LOCKS}
    assert np.array_equal(cases[18][0],cases[17][0])
    # Load regional historical reference only after both blind archives and grids match receipts.
    groups=refs(datetime.fromisoformat(CLOCK))
    reports={};max_pair_delta=0.;max_near_delta=0.;checked=0;diff_n=0
    for n,input_rows in groups.items():
        ll=np.array([v[0] for v in input_rows]).reshape(-1,2)
        eligible={};projected={}
        for zone,(_,domain,*_) in cases.items():
            projected[zone]=project(ll,4326,32600+zone) if len(ll) else ll
            eligible[zone]=shapely.intersects_xy(domain,*projected[zone].T)
        assert np.array_equal(eligible[18],eligible[17])
        mask=eligible[18];selected=ll[mask]
        wet=np.array([row[1] for row in input_rows],dtype=bool)
        gaps=[l+r for (_,_,l,r),include in zip(input_rows,mask) if include]
        info=dict(common_product_count=len(ll),direct_point_in_charted_water=int(wet.sum()),strict_search_cell_count=int(mask.sum()),
                  inside_search_cell_and_point_water=int((mask&wet).sum()),
                  bracket_gap_s_min_median_max=np.quantile(gaps,[0,.5,1]).tolist() if gaps else None,
                  locked_runs={})
        for zone,(_,_,fields,_,_) in cases.items():
            table={}
            for arm,candidates in fields.items():
                c_ll=project(candidates,32600+zone,4326) if len(candidates) else candidates
                if len(selected) and len(c_ll):
                    ns,ms=len(selected),len(c_ll)
                    r=np.broadcast_to(selected[:,None,:],(ns,ms,2));a=np.broadcast_to(c_ll[None,:,:],r.shape)
                    dist=GEOD.inv(r[:,:,0],r[:,:,1],a[:,:,0],a[:,:,1])[2]
                else:
                    dist=np.empty((len(selected),len(c_ll)))
                metric={"WGS84_geodesic":dist}
                for comparison in (18,17):
                    ca=candidates if comparison==zone or not len(candidates) else project(candidates,32600+zone,32600+comparison)
                    metric[f"UTM{comparison}"]=cdist(projected[comparison][mask],ca)
                if dist.size:
                    err=np.abs(metric["UTM17"]-metric["UTM18"])
                    max_pair_delta=max(max_pair_delta,float(err.max()))
                    near=(dist<=120)
                    if near.any():max_near_delta=max(max_near_delta,float(err[near].max()))
                out={}
                for method,dm in metric.items():
                    out[method]={str(gate):counts(dm,gate) for gate in GATES}
                    checked+=len(GATES)
                diff_n+=sum(out["WGS84_geodesic"][str(g)]["matched"]!=out[f"UTM{q}"][str(g)]["matched"] for q in (18,17) for g in GATES)
                table[arm]=out
            info["locked_runs"][f"UTM{zone}"]=table
        reports[str(n)]=info
    shared={k:len(v&cases[17][3][k]) for k,v in cases[18][3].items()}
    result=dict(primary_lock="UTM18",primary_time=CLOCK,primary_bracket_each_side_s=60,primary_distances_m=list(GATES),
                data_source=source.NOAA,source_time_fraction="Linear interpolation in the two unique historical reports",
                projected_geometry={k:v[-1] for k,v in cases.items()},same_scoreable_mask=True,
                common_selected_physical_centers_across_locks=shared,
                largest_17_vs_18_distance_difference_all_scored_pairs_m=max_pair_delta,
                largest_17_vs_18_difference_for_pairs_with_geodesic_at_most_120m_m=max_near_delta,
                different_match_cardinality_using_projected_gate_vs_geodesic=diff_n,
                independently_replayed_count_tables=checked,bracketed_references=reports,
                precision=None,false_alarm_density=None,
                caveat="Anonymous historical AIS reference coincidence. The full archive is not an exhaustive image inventory; unassociated alarms have unresolved identities.")
    (HERE/"association.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
