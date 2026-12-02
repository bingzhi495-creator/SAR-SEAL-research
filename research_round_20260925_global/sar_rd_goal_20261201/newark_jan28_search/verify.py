"""Independent dataframe, per-cell and sparse matching check on the sealed January products."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
import zstandard

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / HERE.name
REF = HERE.parent / "newark_jan28_reference"
INPUT = ROOT / REF.name / "private"
sys.path.insert(0, "E:/SAR/seal/research_notes/sar_rd_goal_20261201/tools_local")
from pyproj import Transformer

spec = spec_from_file_location("prior_independent_test", HERE.parent / "savannah_repeat_search" / "verify.py")
old = module_from_spec(spec)
spec.loader.exec_module(old)
sys.path.insert(0, str(HERE.parent / "newark_january_reference"))
import intake

def references(in_domain):
    bounds = shape(json.loads((INPUT / "newark/common_geometry.geojson").read_bytes()))
    proj, water = intake.water(bounds)
    x0,y0,x1,y1 = bounds.bounds
    path = INPUT / "20250128.csv.zst"
    receipt = json.loads((REF / "archive.json").read_bytes())
    with path.open("rb") as source:
        digest=sha256()
        for chunk in iter(lambda:source.read(2**20),b""): digest.update(chunk)
    assert digest.hexdigest()==receipt["whole_sha256"] and path.stat().st_size==receipt["bytes"]
    plane = json.loads((HERE/"plane.json").read_bytes())
    first,mid,last = map(pd.Timestamp, plane["first_mid_last_transmit_utc"])
    radar = json.loads((REF/"radar.json").read_bytes())
    start,end = [pd.Timestamp(radar["start_utc"])+pd.Timedelta(seconds=t) for t in radar["tx_first_last_s"]]
    schedule={"short":mid,"full":(start + (end-start)/2)}
    names=["base_date_time","mmsi","longitude","latitude","vessel_type"]
    pieces=[]
    nrows=0
    for frame in pd.read_csv(path,compression="zstd",usecols=names,dtype={"mmsi":str},chunksize=120000):
        nrows+=len(frame)
        t=pd.to_datetime(frame.base_date_time,utc=True)
        subset=t.between(min(schedule.values())-pd.Timedelta(seconds=181),max(schedule.values())+pd.Timedelta(seconds=181))
        subset &= frame.longitude.between(x0-.04,x1+.04) & frame.latitude.between(y0-.04,y1+.04)
        pieces.append(frame.loc[subset].assign(t=t[subset]))
    df=pd.concat(pieces)
    df["kind"]=df.vessel_type.map(old.navigation_class)
    result={}
    for key,clock in schedule.items():
        output={k:[] for k in ("bracket30","bracket60","bracket120","direct_short_aperture","direct_whole_aperture")}
        frame=df[df.t.between(clock.floor("s")-pd.Timedelta(seconds=180),clock.floor("s")+pd.Timedelta(seconds=180))]
        for _,g in frame.groupby("mmsi"):
            g=g.drop_duplicates(["t","longitude","latitude","kind"]).sort_values("t")
            if g.kind.nunique()!=1 or g.kind.iloc[0]=="unconfirmed" or g.t.duplicated().any():
                continue
            before=g[g.t<=clock]; after=g[g.t>=clock]
            def include(rule,xy):
                if bounds.covers(Point(xy)):
                    output[rule].append((xy,water.covers(Point(proj(*xy))),in_domain(*xy)))
            if len(before) and len(after):
                a,b=before.iloc[-1],after.iloc[0]
                u=(clock-a.t).value;v=(b.t-clock).value
                p=a[["longitude","latitude"]].to_numpy(float);q=b[["longitude","latitude"]].to_numpy(float)
                xy=(p*v+q*u)/(u+v) if u+v else p
                for r in (30,60,120):
                    if max(u,v)<=r*1e9:
                        include("bracket"+str(r),xy)
            for rule,t0,t1 in (("direct_short_aperture",first,last),("direct_whole_aperture",start,end)):
                hits=g[g.t.between(t0,t1)]
                if len(hits):
                    row=hits.iloc[np.argmin((hits.t-clock).abs())]
                    include(rule,row[["longitude","latitude"]].to_numpy(float))
        result[key]=output
    return result,nrows

def matching(raw, reference, inverse):
    """Compare exact maximum-cardinality links to greedy score order using ellipsoidal distance."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    if len(raw)==0 or len(reference)==0:
        return [0,0,0],[0,0,0]
    lon,lat=inverse.transform(raw[:,1],raw[:,2])
    a=len(raw);b=len(reference)
    x,y=np.array(reference).T
    dd=old.GEOD.inv(np.repeat(lon,b),np.repeat(lat,b),np.tile(x,a),np.tile(y,a))[2].reshape(a,b)
    exact=[];sequential=[]
    for radius in (20,50,120):
        matched=maximum_bipartite_matching(csr_matrix(dd<=radius),perm_type="column")
        occupied=set()
        for row in dd:
            for j in np.argsort(row):
                if row[j]>radius:break
                if int(j) not in occupied:
                    occupied.add(int(j));break
        sequential.append(len(occupied));exact.append(int(np.count_nonzero(matched>=0)))
    return exact,sequential


def run():
    crs=32618
    read=lambda name:json.loads((HERE/name).read_bytes())
    primary=read("results.json")
    receipt=read("blind.json")
    digest=sha256((LOCAL/"water_blind.npz").read_bytes()).hexdigest()
    assert digest == primary["blind_hash"] == receipt["positions_sha256"]
    a=Transformer.from_crs(4326,crs,always_xy=True)
    b=Transformer.from_crs(crs,4326,always_xy=True)
    with patch.object(old,"LOCAL",LOCAL),patch.object(old,"METER",a),patch.object(old,"INVERSE",b):
        eligible,area=old.masks()
        groups,nrows=references(eligible)
        refs=json.loads((REF/"complete_references.json").read_bytes())
        assert nrows==refs["coverage"]["scanned_complete_rows"]
        for k in ("30","60","120","direct"):
            pts=groups["full"]["direct_whole_aperture" if k=="direct" else "bracket"+k]
            assert [len(pts),sum(x[1] for x in pts)]==[refs["counts"][k][s] for s in ("nominal","water")]
        ntests=0; sequential_differences=0
        with np.load(LOCAL/"water_blind.npz") as z:
            for key,pts in groups["short"].items():
                assert [len(pts),sum(w for _,w,_ in pts),sum(s for _,_,s in pts),sum(w and s for _,w,s in pts)]==list(primary["reference"][key].values())
                check=[q for q,w,s in pts if w and s]
                for arm in z.files:
                    raw=z[arm]
                    assert len(raw)==primary["number_alarms"][arm] and np.all(np.diff(raw[:,0])<=0)
                    hits,greedy=matching(raw,check,b)
                    sequential_differences+=sum(i!=j for i,j in zip(hits,greedy))
                    assert hits==[primary["matched_one_to_one"][key][arm][str(r)] for r in (20,50,120)]
                    ntests+=len(hits)
        delta=abs(area["geodesic_search_km2"]-primary["area_and_qa"]["independent_sum_wgs84_geodesic_cells_km2"])
        assert delta<1e-8 and ntests==270
    return dict(frozen_hash=digest,whole_day_rows_independent_dataframe=nrows,full_aperture_admission_counts_match=True,
                independent_mask_and_area=area,full_cell_area_difference_km2=delta,short_window_counts_match=True,
                matched_cells_checked=ntests,mismatches=0,score_order_comparisons_differing_from_maximum_cardinality=sequential_differences,
                scope="Independent grouped time interpolation, per-cell corners, sparse matching and ordered matching. Reuses the chart polygons and frozen candidate scores. The separate precise shoreline clipping was not independently repeated.")

if __name__=="__main__":
    (HERE/"verification.json").write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n",encoding="utf8")

