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
REF = HERE.parent / "newark_january_reference"
INPUT = ROOT / REF.name / "private"
sys.path.insert(0, "E:/SAR/seal/research_notes/sar_rd_goal_20261201/tools_local")
from pyproj import Transformer

spec = spec_from_file_location("prior_independent_test", HERE.parent / "savannah_repeat_search" / "verify.py")
old = module_from_spec(spec)
spec.loader.exec_module(old)
sys.path.insert(0, str(REF))
import intake

def references(in_domain):
    bounds = shape(json.loads((INPUT / "newark/common_geometry.geojson").read_bytes()))
    proj, water = intake.water(bounds)
    x0,y0,x1,y1 = bounds.bounds
    path = INPUT / "reference_work/savannah/noaa_first_32m.zst.part"
    data = path.read_bytes()
    receipt = json.loads((REF / "references.json").read_bytes())
    assert sha256(data).hexdigest() == receipt["coverage"]["sha256_of_entire_scan"]
    decoder = zstandard.ZstdDecompressor().decompressobj()
    expanded = decoder.decompress(data)
    assert not decoder.eof
    complete = BytesIO(expanded[:expanded.rindex(b"\n")+1])
    plane = json.loads((HERE/"plane.json").read_bytes())
    first,mid,last = map(pd.Timestamp, plane["first_mid_last_transmit_utc"])
    radar = json.loads((REF/"radar.json").read_bytes())
    start,end = [pd.Timestamp(radar["start_utc"])+pd.Timedelta(seconds=t) for t in radar["tx_first_last_s"]]
    schedule={"short":mid,"full":(start + (end-start)/2)}
    names=["base_date_time","mmsi","longitude","latitude","vessel_type"]
    pieces=[]
    nrows=0
    for frame in pd.read_csv(complete,usecols=names,dtype={"mmsi":str},chunksize=120000):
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
        for _,g in df.groupby("mmsi"):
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
        refs=json.loads((REF/"references.json").read_bytes())
        assert nrows==refs["coverage"]["scanned_complete_rows"]
        for k in ("30","60","120","direct"):
            pts=groups["full"]["direct_whole_aperture" if k=="direct" else "bracket"+k]
            assert [len(pts),sum(x[1] for x in pts)]==[refs["counts"][k][s] for s in ("nominal","water")]
        ntests=0
        with np.load(LOCAL/"water_blind.npz") as z:
            for key,pts in groups["short"].items():
                assert [len(pts),sum(w for _,w,_ in pts),sum(s for _,_,s in pts),sum(w and s for _,w,s in pts)]==list(primary["reference"][key].values())
                check=[q for q,w,s in pts if w and s]
                for arm in z.files:
                    raw=z[arm]
                    assert len(raw)==primary["number_alarms"][arm] and np.all(np.diff(raw[:,0])<=0)
                    hits=old.tally(raw,check)
                    assert hits==[primary["matched_one_to_one"][key][arm][str(r)] for r in (20,50,120)]
                    ntests+=len(hits)
        delta=abs(area["geodesic_search_km2"]-primary["area_and_qa"]["independent_sum_wgs84_geodesic_cells_km2"])
        assert delta<1e-8 and ntests==270
    return dict(frozen_hash=digest,whole_prefix_rows_independent_dataframe=nrows,full_aperture_admission_counts_match=True,
                independent_mask_and_area=area,full_cell_area_difference_km2=delta,short_window_counts_match=True,
                matched_cells_checked=ntests,mismatches=0,local_score_order_and_maximum_cardinality_agree=True,
                scope="Independent grouped time interpolation, per-cell corners, sparse matching and ordered matching. Reuses the chart polygons and frozen candidate scores. The separate precise shoreline clipping was not independently repeated.")

if __name__=="__main__":
    (HERE/"verification.json").write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n",encoding="utf8")

