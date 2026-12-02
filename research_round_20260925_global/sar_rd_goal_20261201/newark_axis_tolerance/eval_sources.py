"""Local-only, read-only inputs for the two already evaluated civilian port epochs."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point,shape
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
PUB=HERE.parent
BASE=PUB.parent
E=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path[:0]=[str(E/"tools_local"),str(PUB/"newark_january_reference"),str(PUB/"newark_phase_history"),
              str(PUB/"phase_history_rd"),str(PUB/"independent_us_port_reference")]
from pyproj import Geod, Transformer
import association, intake
from verify_reference import navigation_class
from sample import metadata,pvp_array,C
GEOD=Geod(ellps="WGS84")
TO=Transformer.from_crs(4326,32618,always_xy=True)
FROM=Transformer.from_crs(32618,4326,always_xy=True)
ECF=Transformer.from_crs(4979,4978,always_xy=True)
GEOG=Transformer.from_crs(4978,4979,always_xy=True)
READ=lambda p:json.loads(p.read_bytes())
DAYS={
    "23":("newark_january_search","newark_january_reference","newark_january_complete/20250123.csv.zst",
        "c4721e1e19fffe6a7954eb10e38b0afcaa5d5b4e273e205a9ba2f9f5c9984f40",
        "ab66ed5a032fe30c9ce6bb9e92dea8bbcc9a70c3fe0f04086de7f453ed64c834"),
    "28":("newark_jan28_search","newark_jan28_reference","newark_jan28_reference/private/20250128.csv.zst",
        "92d2bca989f4305684f442cd2d30ef85cac568af2725cabb29b456ac0972bb91",
        "6b806674143a3d7e23e217b6d61cd5f8233c91867bec8c15b8e9f343053969cf")
}

def day_info(day):
    search,ref,_,_,lock=DAYS[day]
    plane=READ(PUB/search/"plane.json")
    radar=READ(PUB/ref/"radar.json")
    common=shape(READ(BASE/ref/"private/newark/common_geometry.geojson"))
    project,water=intake.water(common)
    common_utm=transform(TO.transform,shapely.segmentize(common,.001))
    chart_utm=transform(Transformer.from_crs(5070,32618,always_xy=True).transform,shapely.segmentize(water,70))
    with np.load(BASE/search/"plane_cache.npz") as g,patch.object(association,"HERE",PUB/search),patch.object(association,"DATA",BASE/search),patch.object(association,"LOCKS",{18:("","blind.json",lock)}):
        _,domain,fields,_,_=association.mesh(18,32618,(g["xyz"],g["basis"],float(g["spacing"])))
    wetplane=domain.intersection(chart_utm).intersection(common_utm)
    return dict(day=day,search=search,ref=ref,plane=plane,radar=radar,common=common,project=project,water=water,
                domain=domain,wetplane=wetplane,fields=fields)

def source_refs(ctx):
    day=ctx["day"];search,ref,archive,checksum,lock=DAYS[day]
    file=BASE/archive
    with file.open("rb") as handle:
        mark=sha256()
        for block in iter(lambda:handle.read(2**20),b""):mark.update(block)
    assert mark.hexdigest()==checksum
    t0,mid,t1=[pd.Timestamp(t) for t in ctx["plane"]["first_mid_last_transmit_utc"]]
    start=pd.Timestamp(ctx["radar"]["start_utc"])
    lo,hi=[start+pd.Timedelta(seconds=v) for v in ctx["radar"]["tx_first_last_s"]]
    low,high=[(mid.floor("s")+pd.Timedelta(seconds=v)).strftime("%Y-%m-%d %H:%M:%S") for v in (-180,180)]
    x0,y0,x1,y1=ctx["common"].bounds
    frames=[]
    for df in pd.read_csv(file,compression="zstd",chunksize=200000,dtype={"mmsi":str},usecols=["mmsi","base_date_time","longitude","latitude","vessel_type"]):
        keep=df.base_date_time.between(low,high)&df.longitude.between(x0-.04,x1+.04)&df.latitude.between(y0-.04,y1+.04)
        frames.append(df[keep])
    local=pd.concat(frames)
    local["t"]=pd.to_datetime(local.base_date_time,utc=True);local["kind"]=local.vessel_type.map(navigation_class)
    groups={k:[] for k in ("bracket30","bracket60","bracket120","direct_short_aperture","direct_whole_aperture")}
    for _,tr in local.groupby("mmsi"):
        tr=tr.drop_duplicates(["t","longitude","latitude","kind"]).sort_values("t")
        if tr.kind.nunique()!=1 or tr.kind.iloc[0]=="unconfirmed" or tr.t.duplicated().any():continue
        before=tr[tr.t<mid];after=tr[tr.t>=mid]
        for rule in groups:
            if rule.startswith("bracket"):
                if not len(before) or not len(after):continue
                a,b=before.iloc[-1],after.iloc[0]
                if max(mid-a.t,b.t-mid)>pd.Timedelta(seconds=int(rule[7:])):continue
                w=(mid-a.t)/(b.t-a.t)
                p=np.array([a.longitude,a.latitude])*(1-w)+w*np.array([b.longitude,b.latitude])
            else:
                l,h=(t0,t1) if rule=="direct_short_aperture" else (lo,hi)
                subset=tr[tr.t.between(l,h)]
                if not len(subset):continue
                a=subset.iloc[np.argmin(np.abs(subset.t-mid))]
                p=np.array([a.longitude,a.latitude])
            if ctx["common"].covers(Point(p)) and ctx["water"].covers(Point(ctx["project"](*p))) and ctx["domain"].covers(Point(TO.transform(*p))):
                groups[rule].append(p)
    expected=READ(PUB/search/"results.json") if day=="28" else READ(PUB/"newark_january_complete/results.json")
    for rule,rows in groups.items():
        cnt=expected["reference"][rule]["charted_and_searched"] if day=="28" else expected["reference"]["short_aperture"][rule]["searchable_and_charted"]["complete"]
        assert len(rows)==cnt
    return {k:np.asarray(rows).reshape(-1,2) for k,rows in groups.items()}

def pvp(ctx):
    folder=BASE/ctx["search"]/"cphd_ranges"
    class SmallFile:
        def __init__(self):
            self.size=READ(folder/"object.json")["size"]
            self.files=[]
            for path in folder.glob("*.bin"):
                start,n=map(int,path.stem.split("_"))
                if n<2**20:
                    self.files.append((start,start+n,path))
        def part(self,offset,n):
            for start,end,f in self.files:
                if start<=offset and offset+n<=end:
                    with f.open("rb") as stream:
                        stream.seek(offset-start);buf=stream.read(n)
                    assert len(buf)==n
                    return buf
            raise ValueError("Requested metadata not present in the ordinary local metadata cache")
    src=SmallFile();meta=metadata(src);start=ctx["plane"]["first_vector_index"]
    _,data=pvp_array(src,meta,start,64)
    epoch=pd.Timestamp(ctx["radar"]["start_utc"])
    shifts=[abs((epoch+pd.Timedelta(seconds=s)-pd.Timestamp(t)).value)*1.e-9 for s,t in zip(data["TxTime"][[0,-1]],[ctx["plane"]["first_mid_last_transmit_utc"][i] for i in (0,2)])]
    assert max(shifts)<1.e-6 and np.all(np.diff(data["TxTime"])>0)
    return data,meta[3]

def directions(ll,p):
    """Components in local geodetic East, North of the two-way range gradient."""
    ll=np.asarray(ll).reshape(-1,2)
    if len(ll)==0:return np.empty((0,2))
    lon,lat=np.radians(ll).T
    xyz=np.array(ECF.transform(*ll.T,np.zeros(len(ll)))).T
    east=np.column_stack((-np.sin(lon),np.cos(lon),np.zeros(len(ll))))
    north=np.column_stack((-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)))
    grad=np.zeros_like(xyz)
    for name in ("TxPos","RcvPos"):
        delta=xyz-np.mean(p[name][31:33],axis=0)
        grad+=delta/np.linalg.norm(delta,axis=1)[:,None]
    out=np.column_stack((np.sum(grad*east,axis=1),np.sum(grad*north,axis=1)))
    return out/np.linalg.norm(out,axis=1)[:,None]

def converted(ll):
    return np.column_stack(TO.transform(*np.asarray(ll).T)) if len(ll) else np.empty((0,2))
