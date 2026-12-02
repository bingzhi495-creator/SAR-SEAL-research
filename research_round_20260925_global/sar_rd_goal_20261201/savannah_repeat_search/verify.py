"""Independently check frozen masks, geodesic cell areas and all anonymous associations."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
import zstandard

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]
LOCAL=DATA/HERE.name
REF=HERE.parent/"independent_us_port_reference"
sys.path.insert(0,str(REF))
from verify_reference import navigation_class
try:
    from pyproj import Geod,Transformer
except ImportError:
    sys.path.insert(0,"E:/SAR/seal/research_notes/sar_rd_goal_20261201/denmark_sar_teacher/private/geodeps")
    from pyproj import Geod,Transformer
GEOD=Geod(ellps="WGS84")
LL=Transformer.from_crs(4978,4326,always_xy=True)
METER=Transformer.from_crs(4326,32617,always_xy=True)
INVERSE=Transformer.from_crs(32617,4326,always_xy=True)


def masks():
    with np.load(LOCAL/"water_domain.npz") as domain:
        wet=domain["water"]
        scored=domain["scoreable"]
        x=domain["center_x"]
        y=domain["center_y"]
    frame=np.ones((13,13),"i2");frame[4:9,4:9]=0
    rec=wet&(convolve(wet.astype("i2"),frame,mode="constant",cval=0)>=36)
    assert np.array_equal(rec,scored)
    with np.load(LOCAL/"plane_cache.npz") as plane:
        centers=plane["xyz"][wet]
        vec=plane["basis"]*float(plane["spacing"])/2
    polys=[];areas=[]
    for a,b in [(-1,-1),(-1,1),(1,1),(1,-1)]:
        xyz=centers+a*vec[0]+b*vec[1]
        lon,lat,_=LL.transform(*xyz.T)
        polys.append(np.column_stack([lon,lat]))
    ring=np.stack(polys,axis=1)
    for square in ring:
        area,_=GEOD.polygon_area_perimeter(*square.T)
        areas.append(abs(area)/1e6)
    active=scored[wet]
    available=cKDTree(np.column_stack((x[wet][active],y[wet][active])))
    active_polys=ring[active]
    def inside(lon,lat):
        ids=available.query_ball_point(METER.transform(lon,lat),30)
        return any(Polygon(active_polys[k]).covers(Point(lon,lat)) for k in ids)
    return inside,dict(all_wet_cells=int(wet.sum()),searchable_cells=int(scored.sum()),
                       geodesic_water_km2=sum(areas),geodesic_search_km2=sum(np.asarray(areas)[active]))


def positions(inside,mid,from_to,short_range):
    path=DATA/REF.name/"savannah/noaa_first_32m.zst.part"
    buf=path.read_bytes()
    assert sha256(buf).hexdigest()==json.loads((REF/"references.json").read_bytes())["read_coverage"]["sha256_of_contiguous_source_prefix"]
    decoder=zstandard.ZstdDecompressor().decompressobj()
    plain=decoder.decompress(buf)
    assert not decoder.eof
    lo=(mid.floor("s")-pd.Timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    hi=(mid.floor("s")+pd.Timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    names=["base_date_time","mmsi","vessel_type","longitude","latitude"]
    # Same predeclared padded catalogue footprint as NOAA prefix admission.
    from shapely.geometry import shape
    bounds=shape(json.loads((DATA/REF.name/"savannah/newark/common_geometry.geojson").read_bytes())).bounds
    x0,y0,x1,y1=bounds
    parts=[]
    for df in pd.read_csv(BytesIO(plain[:plain.rindex(b"\n")+1]),usecols=names,dtype={"mmsi":str},chunksize=150000):
        selected=df.base_date_time.between(lo,hi)&df.longitude.between(x0-.04,x1+.04)&df.latitude.between(y0-.04,y1+.04)
        parts.append(df.loc[selected])
    data=pd.concat(parts,ignore_index=True)
    data["time"]=pd.to_datetime(data.base_date_time,utc=True)
    data["cls"]=data.vessel_type.map(navigation_class)
    out={k:[] for k in ["bracket_30s","bracket_60s","bracket_120s","direct_short","direct_full"]}
    for _,g in data.groupby("mmsi"):
        if g.cls.nunique()!=1 or g.cls.iloc[0]=="unconfirmed":continue
        g=g.drop_duplicates(["time","longitude","latitude","cls"]).sort_values("time")
        if g.time.duplicated().any():continue
        left=g[g.time<=mid];right=g[g.time>=mid]
        if len(left) and len(right):
            aa,bb=left.iloc[-1],right.iloc[0]
            dt1=(mid-aa.time).value/1e9;dt2=(bb.time-mid).value/1e9
            loca=aa[["longitude","latitude"]].to_numpy(dtype=float);locb=bb[["longitude","latitude"]].to_numpy(dtype=float)
            point=loca if dt1+dt2==0 else (dt2*loca+dt1*locb)/(dt1+dt2)
            if inside(*point):
                for t in (30,60,120):
                    if max(dt1,dt2)<=t:out[f"bracket_{t}s"].append(point)
        for rule,bounds in [("direct_short",short_range),("direct_full",from_to)]:
            branch=g[g.time.between(*bounds)]
            if len(branch):
                r=branch.loc[(branch.time-mid).abs().idxmin()]
                if inside(r.longitude,r.latitude):out[rule].append([r.longitude,r.latitude])
    return out


def tally(alarms,pts):
    n,m=len(alarms),len(pts)
    if n*m==0:return [0,0,0]
    lon,lat=INVERSE.transform(alarms[:,1],alarms[:,2])
    x,y=np.asarray(pts).T
    _,_,dist=GEOD.inv(np.repeat(lon,m),np.repeat(lat,m),np.tile(x,n),np.tile(y,n))
    dist=np.reshape(dist,(n,m))
    results=[]
    for radius in (20,50,120):
        edges=dist<=radius
        opt=maximum_bipartite_matching(csr_matrix(edges),perm_type="column")
        # Independently assert that score-priority with a nearest unassigned choice attains that maximum here.
        claimed=set()
        for row in dist:
            for j in np.argsort(row):
                if row[j]>radius:break
                if int(j) not in claimed:
                    claimed.add(int(j));break
        assert np.count_nonzero(opt>=0)==len(claimed)
        results.append(len(claimed))
    return results


def run():
    read=lambda path:json.loads(path.read_bytes())
    blind=read(HERE/"blind.json")
    digest=sha256((LOCAL/"water_blind.npz").read_bytes()).hexdigest()
    assert digest==blind["positions_sha256"] and blind["frozen_no_labels"]
    domain,geometry=masks()
    t0,mid,t1=map(pd.Timestamp,read(HERE/"plane.json")["first_mid_last_transmit_utc"])
    meta=read(REF/"radar_supplement.json")
    full=[pd.Timestamp(meta["start_utc"])+pd.Timedelta(seconds=s) for s in meta["tx_first_last_s"]]
    pts=positions(domain,mid,full,(t0,t1))
    with np.load(LOCAL/"water_blind.npz") as z:
        pairs={}
        for k in z.files:
            arr=z[k];channel,level=k.split("__")
            assert len(arr)==blind["alarms"][channel][level]
            assert np.all(np.diff(arr[:,0])<=0)
            assert all(domain(*INVERSE.transform(x,y)) for _,x,y in arr)
            pairs[k]={r:tally(arr,p) for r,p in pts.items()}
    main=read(HERE/"results.json")
    aliases={"bracket_30s":"bracket30","bracket_60s":"bracket60","bracket_120s":"bracket120",
             "direct_full":"direct_whole_aperture","direct_short":"direct_short_aperture"}
    count=0
    for key,results in pairs.items():
        for rule,hits in results.items():
            source=main["one_to_one_anonymous_hits"][aliases[rule]][key]
            assert hits==[source[str(radius)] for radius in (20,50,120)]
            count+=len(hits)
    deviation=abs(main["where"]["independent_sum_wgs84_geodesic_cells_km2"]-geometry["geodesic_search_km2"])
    assert count==270 and deviation<1e-8
    return dict(mask_and_geodesic_area=geometry,positions_sha256=digest,reference_denominators={k:len(v) for k,v in pts.items()},
                main_receipt_comparisons=count,mismatched_hits=0,full_cell_area_difference_km2=deviation,
                area_scope="Full eligible physical cells. The primary evaluation also clips their union against charted water and the common product outline; this check does not independently reclip the shoreline.",
                matching="Independent exact maximum one-to-one cardinality; verified equal to score-ordered nearest-unclaimed in every cell.",
                radii_m=[20,50,120],matches=pairs,scope="Only existing contiguous NOAA prefix. No full-search identity labels and no case locations included.")


if __name__=="__main__":
    (HERE/"verification.json").write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n",encoding="utf8")
