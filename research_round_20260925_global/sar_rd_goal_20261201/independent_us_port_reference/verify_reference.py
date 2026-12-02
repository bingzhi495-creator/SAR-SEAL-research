"""Independent aggregate verification of a bounded 2025 historical NOAA public-stream prefix."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiLineString, Point, shape
import zstandard

HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
PRIVATE=BASE/HERE.name/"savannah"


def navigation_class(v):
    if pd.isna(v):return "unconfirmed"
    code=int(v)
    if code==30:return "fishing"
    if code in (31,32,52):return "tug_towing"
    return {6:"passenger",7:"cargo",8:"tanker"}.get(code//10,"unconfirmed")


def hydro_test(common):
    """Perform a point-in-polygon test on local Census NAD83 geometry without reading any AIS positions."""
    try:
        from pyproj import Transformer
    except ModuleNotFoundError:
        sys.path.insert(0,"E:/SAR/seal/research_notes/sar_rd_goal_20261201/denmark_sar_teacher/private/geodeps")
        from pyproj import Transformer
    nad83=Transformer.from_crs(4326,4269,always_xy=True).transform
    xmin,ymin,xmax,ymax=common.bounds
    polys=[]
    for county in ('13051','45053'):
        stem='tl_2024_'+county+'_areawater'
        with ZipFile(BASE/"phase_history_rd"/(stem+".zip")) as z:
            data=z.read(stem+".shp")
        at=100
        while at<len(data):
            nbytes=2*struct.unpack_from(">i",data,at+4)[0]
            start=at+8
            kind=struct.unpack_from("<i",data,start)[0]
            at=start+nbytes
            if not kind:continue
            assert kind==5
            x0,y0,x1,y1,parts,count=struct.unpack_from("<ddddii",data,start+4)
            if x1<xmin-.01 or y1<ymin-.01 or x0>xmax+.01 or y0>ymax+.01:continue
            cuts=np.append(np.frombuffer(data,"<i4",parts,start+44),count)
            xy=np.frombuffer(data,"<f8",2*count,start+44+4*parts).reshape(-1,2)
            lines=MultiLineString([xy[a:b] for a,b in zip(cuts,cuts[1:])])
            polys.append(shapely.make_valid(shapely.build_area(lines)))
        assert at==len(data)
    def covered(x,y):
        return any(p.covers(Point(*nad83(x,y))) for p in polys)
    return covered


def run():
    source=json.loads((HERE/"radar_supplement.json").read_bytes())
    expected=json.loads((HERE/"references.json").read_bytes())
    start=pd.Timestamp(source["start_utc"])
    first,last=[start+pd.to_timedelta(t,unit='s') for t in source["tx_first_last_s"]]
    mid=first+(last-first)/2
    nominal=mid.floor("s")
    a=(nominal-pd.Timedelta(minutes=3)).strftime("%Y-%m-%d %H:%M:%S")
    b=(nominal+pd.Timedelta(minutes=3)).strftime("%Y-%m-%d %H:%M:%S")
    common=shape(json.loads((PRIVATE/"newark/common_geometry.geojson").read_bytes()))
    water=hydro_test(common)
    comp=(PRIVATE/"noaa_first_32m.zst.part").read_bytes()
    digest=hashlib.sha256(comp).hexdigest()
    assert len(comp)==32*1024**2 and digest==expected["read_coverage"]["sha256_of_contiguous_source_prefix"]
    decoder=zstandard.ZstdDecompressor().decompressobj()
    text=decoder.decompress(comp)
    cut=text.rindex(b"\n")+1
    assert not decoder.eof
    n=nt=0
    pool=[]
    names=["mmsi","base_date_time","longitude","latitude","vessel_type"]
    for chunk in pd.read_csv(io.BytesIO(text[:cut]),chunksize=125000,usecols=names,dtype={"mmsi":str}):
        n+=len(chunk)
        window=chunk[chunk.base_date_time.between(a,b)]
        nt+=len(window)
        x0,y0,x1,y1=common.bounds
        pool.append(window[window.longitude.between(x0-.04,x1+.04)&window.latitude.between(y0-.04,y1+.04)])
    pool=pd.concat(pool,ignore_index=True)
    pool["class"]=pool.vessel_type.map(navigation_class)
    pool["time"]=pd.to_datetime(pool.base_date_time,utc=True)
    rules=("bracket_30s","bracket_60s","bracket_120s","direct_during_full_aperture")
    counts={r:{"common":{},"charted_water":{}} for r in rules}
    details={r:[] for r in rules}
    for _,g in pool.groupby("mmsi"):
        if len(g["class"].unique())!=1 or g["class"].iloc[0]=="unconfirmed":continue
        label=g["class"].iloc[0]
        g=g.drop_duplicates(["time","longitude","latitude","class"]).sort_values("time")
        if g.time.duplicated().any():continue
        def record(rule,xy,value):
            if not common.covers(Point(*xy)):return
            scopes=["common"]
            if water(*xy):
                scopes.append("charted_water")
                details[rule].append(value)
            for scope in scopes:
                c=counts[rule][scope];c[label]=c.get(label,0)+1
        pre=g[g.time<mid];post=g[g.time>=mid]
        if len(pre) and len(post):
            left,right=pre.iloc[-1],post.iloc[0]
            low=(mid-left.time).value/1e9;high=(right.time-mid).value/1e9
            ll0=left[["longitude","latitude"]].to_numpy(dtype=float)
            ll1=right[["longitude","latitude"]].to_numpy(dtype=float)
            xy=(high*ll0+low*ll1)/(low+high)
            for d in (30,60,120):
                if max(low,high)<=d:record(f"bracket_{d}s",xy,[low,high])
        direct=g[g.time.between(first,last)]
        if len(direct):
            row=direct.loc[(direct.time-mid).abs().idxmin()]
            record("direct_during_full_aperture",row[["longitude","latitude"]].to_numpy(dtype=float),(row.time-mid).value/1e9)
    for rule in rules:
        for scope,res in counts[rule].items():
            ex=expected["reference"][rule][scope]
            assert res==ex["civil_types"] and sum(res.values())==ex["total"]
    assert [n,nt,len(pool)]==[expected["read_coverage"][k] for k in ("scanned_complete_rows","matching_time_rows","time_and_padded_bbox_rows")]
    def interval(v):return [float(min(v)),float(max(v))] if v else None
    core=details["bracket_60s"]
    return dict(prefix_bytes=len(comp),prefix_sha256=digest,complete_prefix_rows=n,discarded_incomplete_tail_bytes=len(text)-cut,
                full_day_verified=False,utc_window_rows=nt,padded_time_space_rows=len(pool),
                mid_utc=mid.isoformat(),reproduced_classes_and_counts=counts,
                primary_60s_left_seconds_range=interval([x[0] for x in core]),
                primary_60s_right_seconds_range=interval([x[1] for x in core]),
                primary_60s_gap_seconds_range=interval([sum(x) for x in core]),
                signed_direct_offset_seconds_range=interval(details["direct_during_full_aperture"]),
                offset_definition="Signed observed UTC minus measured full-aperture midpoint; no reference to a cropped imaging interval.",
                water_method="Same dated Census county polygons; independent geographic containment check after WGS84 to NAD83. No search mask and no ship detection evaluated.")


if __name__=="__main__":
    result=run()
    (HERE/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
