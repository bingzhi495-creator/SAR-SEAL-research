"""Check independently charted static reference candidates against the Borneo 3AED overpass."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import zlib

import numpy as np
import requests
from pypdf import PdfReader
from shapely.geometry import Point, Polygon

HERE=Path(__file__).resolve().parent
DATE="2024-08-13"
RAW="S1A_IW_RAW__0SDV_20240813T220557_20240813T220629_055200_06BA72_3AED"
ZARR="s1a-iw-raw-s-vh-20240813t220557-20240813t220629-055200-06ba72.zarr"
HF="https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"+ZARR+"/"
CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
CHART="https://hydro.gov.my/index.php/list-of-jd-download"
MPABD="https://mpabd.gov.bn/notice-to-mariners-2024/"
EARTH="https://earth-search.aws.element84.com/v1/search"
START=datetime.fromisoformat(DATE+"T22:05:57.237+00:00")
END=datetime.fromisoformat(DATE+"T22:06:29.636+00:00")
MAX_COG=2_000_000


class PublicSession(requests.Session):
    def __init__(self):
        super().__init__()
        self.auth=lambda req:req

    def rebuild_auth(self, req, response):
        req.headers.pop("Authorization", None)


def read(url, cap, *, q=None, span=None, allowed_errors=()):
    header={"Accept-Encoding":"identity"}
    if span:
        header["Range"]=f"bytes={span[0]}-{span[1]}"
    with PublicSession() as s, s.get(url, params=q, headers=header, stream=True, timeout=(6,22)) as r:
        if r.status_code not in allowed_errors:
            r.raise_for_status()
        b=r.raw.read(cap+1)
        if len(b)>cap:
            raise ValueError(f"Response byte ceiling exceeded: {url.split('?')[0]}")
        c=r.headers.get("Content-Range")
        document={"status":r.status_code,"bytes":len(b)}
        if span:
            m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",c or "")
            if r.status_code!=206 or not m or tuple(map(int,m.groups()[:2]))!=span or len(b)!=span[1]-span[0]+1:
                raise ValueError("Transport did not preserve the verified range")
            document["object_bytes"]=int(m[3])
        return b,document


def js(url, cap, **kw):
    b,h=read(url,cap,**kw)
    return json.loads(b),h


def chart():
    b,h=read(CHART,570_000,q={"catid":218,"id":84,"m":0,"task":"download.send"})
    p=PdfReader(io.BytesIO(b)).pages[3].extract_text()
    section=p[p.index("170/2015"):p.index("171/2015")]
    pairs=re.findall(r"\b05[^\d\r\n]+(\d+)['’]\.(\d+)N,\s*114[^\d\r\n]+(\d+)['’]\.(\d+)E",section,re.I)
    out=list(dict.fromkeys((114+(int(lon)+int(flon)/10**len(flon))/60,
             5+(int(lat)+int(flat)/10**len(flat))/60) for lat,flat,lon,flon in pairs))
    if len(pairs)!=10 or len(out)!=5 or "WGS 84" not in section:
        raise ValueError("The official duplicate chart correction could not be parsed")
    return np.asarray(out),h|{"chart":"170/2015, MAL 752 and MAL 754","records":len(out),
                                           "publication_sha256":hashlib.sha256(b).hexdigest()}


def as_time(s):
    return datetime.fromisoformat(s.replace("Z","+00:00"))


def polygon(row):
    vals=np.array(row["polygons"][0][0].split(),dtype=float).reshape(-1,2)
    return Polygon(vals[:,::-1])


def raw_group(i):
    url=HF+f"burst_{i}/"
    s,h=read(url+"zarr.json?instrument_prefix=8192",8192,span=(0,8191))
    t=s.decode("ascii")
    start=t.index("{",t.index("[",t.index('"metadata"')))
    p,_=json.JSONDecoder().raw_decode(t,start)
    shape,_=js(url+"echo/zarr.json",4096)
    width=shape["shape"][1]
    if width!=p["samples_per_line"] or not p["sync_marker_valid"] or p["error_flag"] or p["signal_type_name"]!="echo":
        raise ValueError("Raw packet semantics or measurement shape mismatch")
    t=datetime(1980,1,6,tzinfo=timezone.utc)+timedelta(seconds=p["coarse_time"]-18,microseconds=p["fine_time"]*1e6)
    endpoint=t+timedelta(seconds=(shape["shape"][0]-1)*p["pri"])
    return {"group":i,"swath":f"IW{p['swath_number']-9}","read_first_utc":t.isoformat(),
            "estimated_end_utc":endpoint.isoformat(),"shape":shape["shape"],"head":h}


def radar(points):
    sc,h=js(CMR,50_000,q={"provider":"ASF","producer_granule_id":RAW,"page_size":15})
    raw=sc["feed"]["entry"]
    if len(raw)!=2 or not polygon(raw[0]).equals(polygon(raw[1])):
        raise ValueError("Expected one RAW product represented by two ASF records")
    f,h2=js(CMR,550_000,q={"collection_concept_id":"C2709161906-ASF",
               "temporal":DATE+"T22:05:51Z,"+DATE+"T22:06:35Z","page_size":200})
    rows=f["feed"]["entry"]
    by_take=[r for r in rows if "_VH_" in r["title"] and
             any("_055200_06BA72_" in l.get("href","") and l["href"].endswith(".xml") for l in r["links"])]
    by_site=[(r,int(sum(polygon(r).covers(Point(*p)) for p in points))) for r in by_take]
    with ThreadPoolExecutor(7) as pool:
        groups=dict(zip((0,25,28,31,34),pool.map(raw_group,(0,25,28,31,34))))
    selected=[]
    for r,ct in by_site:
        if not ct:
            continue
        t=as_time(r["time_start"])
        matches=[g for g in groups.values() if g["swath"] in r["title"] and
                 abs((as_time(g["read_first_utc"])-t).total_seconds())<.003]
        (g,)=matches
        selected.append({"slc_burst_id":r["title"],"slc_catalog_id":r["id"],
                         "slc_time_start":r["time_start"],"slc_time_stop":r["time_end"],
                         "charted_fixed_sites_in_slc_nominal_polygon":ct,"raw_group":g["group"],
                         "raw_minus_slc_start_ms":1000*(as_time(g["read_first_utc"])-t).total_seconds()})
    return {"raw_name":RAW,"raw_ids":[r["id"] for r in raw],"raw_catalogue":h,
            "charted_fixed_sites_in_raw_nominal_polygon":sum(polygon(raw[0]).covers(Point(*p)) for p in points),
            "slc_catalogue":h2,"same_take_vh_slc_bursts":len(by_take),
            "group_metadata":groups,"groups_with_charted_points":selected,"waveform_science_bytes":0}


def utm50(lon,lat):
    # Transverse Mercator, WGS84, zone 50 North, through the sixth order.
    a=6378137.; f=1/298.257223563; es=f*(2-f); ep=es/(1-es)
    lam,phi=np.deg2rad([lon-117,lat])
    s,c=np.sin(phi),np.cos(phi)
    t=np.tan(phi)**2; k=.9996
    n=a/np.sqrt(1-es*s*s)
    v=lam*c; u=ep*c*c
    m=a*((1-es/4-3*es**2/64-5*es**3/256)*phi
        -(3*es/8+3*es**2/32+45*es**3/1024)*np.sin(2*phi)
        +(15*es**2/256+45*es**3/1024)*np.sin(4*phi)-(35*es**3/3072)*np.sin(6*phi))
    return 500000+k*n*(v+(1-t+u)*v**3/6+(5-18*t+t*t+72*u-58*ep)*v**5/120), k*(m+n*np.tan(phi)*
           (v*v/2+(5-t+9*u+4*u*u)*v**4/24+(61-58*t+t*t+600*u-330*ep)*v**6/720))


def local_tiles(asset, coordinates, radius, counter, overview=0):
    url=asset["href"]
    if not url.startswith("https://sentinel-cogs.s3.us-west-2.amazonaws.com/"):
        raise ValueError("Unexpected COG host")
    h,receipt=read(url,32768,span=(0,32767))
    counter[0]+=len(h)
    if h[:4]!=bytes.fromhex("49492a00"):
        raise ValueError("Expected little-endian standard TIFF")
    off,=struct.unpack_from("<I",h,4)
    for _ in range(overview):
        n,=struct.unpack_from("<H",h,off)
        off,=struct.unpack_from("<I",h,off+2+12*n)
        if not off:
            raise ValueError("Requested optical overview is absent")
    cnt,=struct.unpack_from("<H",h,off)
    tags={i:(t,n,x) for i,t,n,x in (struct.unpack_from("<HHII",h,off+2+12*j) for j in range(cnt))}
    height,width=asset["proj:shape"]
    sx,_,left,_,dy,top=asset["proj:transform"]
    factor=2**overview
    width,height=math.ceil(width/factor),math.ceil(height/factor)
    sx,dy=sx*factor,dy*factor
    if (tags[256][2],tags[257][2])!=(width,height) or sx<=0 or dy>=0:
        raise ValueError("Unexpected product transform")
    bits,compress,pred,size,sheight=[tags[k][2] for k in (258,259,317,322,323)]
    if (compress,pred,size==sheight)==(8,2,True) and bits in (8,16):
        data_type="u1" if bits==8 else "<u2"
    else:
        raise ValueError("Unexpected optical COG encoding")
    lengths=[struct.unpack_from(f"<{tags[k][1]}I",h,tags[k][2]) for k in (324,325)]
    tiles_per_row=math.ceil(width/size);cache={}
    def value(row,col):
        num=(row//size)*tiles_per_row+(col//size)
        if num not in cache:
            ptr,n=lengths[0][num],lengths[1][num]
            if counter[0]+n>MAX_COG:
                raise ValueError("Civil optical check reached transfer ceiling")
            b,info=read(url,n,span=(ptr,ptr+n-1))
            if info["object_bytes"]!=receipt["object_bytes"]:
                raise ValueError("COG object changed between ranges")
            raw=zlib.decompress(b)
            matrix=np.frombuffer(raw,dtype=data_type).reshape(size,size)
            cache[num]=np.cumsum(matrix,axis=1,dtype=matrix.dtype)
            counter[0]+=n
            counter[1]+=1
        return cache[num][row%size,col%size]
    windows=[]
    for x,y in coordinates:
        center_col,center_row=int((x-left)/sx),int((y-top)/dy)
        windows.append(np.array([[value(r,c) for c in range(center_col-radius,center_col+radius+1)]
                                  for r in range(center_row-radius,center_row+radius+1)]))
    return windows


def optical(points):
    d,h=js(EARTH,180_000,q={"collections":"sentinel-2-l2a","bbox":"114.73,5.17,114.775,5.26",
                 "datetime":"2024-08-02T00:00:00Z/2024-08-25T23:59:59Z","limit":20})
    features=sorted(d["features"],key=lambda x:x["properties"]["datetime"])
    xy=[utm50(*q) for q in points]
    count=[0,0]
    archive=[]
    dates_by_site=[set() for _ in points]
    r,c=np.indices((9,9))-4
    disk=(r*r+c*c)<=4
    exterior=(r*r+c*c>=9)&(r*r+c*c<=16)
    choices={}
    for feature in features:
        if feature["properties"].get("proj:epsg")!=32650:
            raise ValueError("Unexpected optical asset grid")
        day=feature["properties"]["datetime"]
        local=local_tiles(feature["assets"]["scl"],xy,3,count)
        clear=[bool(np.isin(p,[4,5,6]).mean()>=.90) for p in local]
        observations={"name":feature["id"],"utc":day,"locally_clear_sites":sum(clear),
                      "sites_with_predefined_contrast":None}
        side="before" if as_time(day)<START else "after"
        gap=min(abs((as_time(day)-START).total_seconds()),abs((as_time(day)-END).total_seconds()))
        if any(clear) and (side not in choices or (sum(clear),-gap)>choices[side][0]):
            choices[side]=((sum(clear),-gap),feature,clear,observations)
        archive.append(observations)
    finished=[]
    note=None
    for side,(_,feature,clear,observations) in choices.items():
        try:
            windows=local_tiles(feature["assets"]["red"],[x for x,a in zip(xy,clear) if a],4,count,overview=1)
        except (ValueError,requests.RequestException) as exc:
            note=type(exc).__name__+": "+str(exc)
            continue
        observations["sites_with_predefined_contrast"]=0
        for i,w in zip(np.flatnonzero(clear),windows):
            peak=float(np.max(w[disk]))
            median=float(np.median(w[exterior]))
            if peak-median>=250 and peak>=1.25*median:
                dates_by_site[i].add(side)
                observations["sites_with_predefined_contrast"]+=1
        finished.append(side)
    both=sum(v=={"before","after"} for v in dates_by_site)
    return {"stac":h,"tiles":archive,"repeat_contrast_on_both_sides":both if len(finished)==2 else None,
            "tested_reflectance_sides":finished,"reflectance_reason_if_limited":note,
            "range_bytes":count[0],"range_tiles":count[1],
            "scope":"Local 20 m SCL clear classes; optional red 20 m overview contrast within 2 cells, median ambient 3–4 cells."}


def main():
    pts,chart_receipt=chart()
    with ThreadPoolExecutor(3) as pool:
        task=pool.submit(radar,pts)
        ext=pool.submit(optical,pts)
        notice=pool.submit(read,MPABD,330_000,allowed_errors=(403,))
        radar_receipt=task.result()
        try:
            optical_receipt=ext.result()
        except (ValueError,requests.RequestException) as err:
            optical_receipt={"error":type(err).__name__,"detail":str(err)}
        try:
            _, notice_receipt=notice.result()
        except requests.RequestException as err:
            notice_receipt={"error":type(err).__name__}
    report={"chart":chart_receipt,"radar":radar_receipt,"independent_optical":optical_receipt,
            "port_notice_2024_access":notice_receipt,
            "scope":"Historical civilian static chart features. Data sources and counts only, no exact site coordinates or science image arrays persisted."}
    (HERE/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(report))


if __name__=="__main__":
    main()
