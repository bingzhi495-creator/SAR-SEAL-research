"""Bounded BfG ZIP64 flight-clock and official Sentinel-1 catalogue audit."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from io import BytesIO,StringIO
import json
from pathlib import Path
from struct import unpack_from
from zlib import crc32,decompress,decompressobj

from PIL import Image
import requests
from shapely.geometry import Point,Polygon

ROOT="https://zenodo.org/api/records/13953070/files/"
NBS="https://nbstds.met.no/thredds/"
CMR="https://cmr.earthdata.nasa.gov/search/granules.umm_json"
ZIP={"20220712_Tnw_Otterndorf.zip":11188648832,
     "20220712_Tnw_NeufelderkoogPriel.zip":6748193281,
     "20220720_Thw_Neufeld.zip":8971009572}
DAYS={"0712":("2022-07-12T05:33:04Z","2022-07-12T05:34:08Z"),
      "0720":("2022-07-20T17:17:13Z","2022-07-20T17:18:17Z")}
MET_RAW={
 "12":"S1A_IW_RAW__0SDV_20220712T053331_20220712T053404_044063_054275_5D4F",
 "20":"S1A_IW_RAW__0SDV_20220720T171740_20220720T171812_044187_05462D_6040"}
LOC={"Otterndorf_fixed_coastal_point":(8.883,53.826),"Neufeld_fixed_coastal_point":(9.012,53.899)}


def get(url,params=None,window=None):
    headers={"Accept-Encoding":"identity"}
    size=130_000
    if window:
        a,b=window
        headers["Range"]=f"bytes={a}-{b}"
        size=b-a+1
    for i in range(2):
        try:
            with requests.Session() as session:
                session.auth=lambda request:request
                with session.get(url,params=params,headers=headers,timeout=(6,8),stream=True,
                                 allow_redirects=False) as response:
                    raw=response.raw.read(size if window else size+1,decode_content=True)
                    state={"url":response.url,"http":response.status_code,"bytes":len(raw),
                           "sha256":sha256(raw).hexdigest(),"range":response.headers.get("Content-Range")}
                    if len(raw)>size:
                        raise ValueError("Public response exceeded cap")
                    if response.status_code not in (429,502,503,504) or i==1:
                        return raw,state
        except requests.RequestException as error:
            if i==1:
                return b"",{"url":url,"condition":type(error).__name__}
    raise RuntimeError("No bounded response")


def byte_range(key,a,b):
    data,meta=get(ROOT+key+"/content",window=(a,b))
    assert meta.get("http")==206 and len(data)==b-a+1
    assert meta["range"]==f"bytes {a}-{b}/{ZIP[key]}"
    return data,meta


def zip_index(name):
    size=ZIP[name]
    t,tail=byte_range(name,size-65536,size-1)
    p=t.rfind(b"PK\x05\x06")
    assert p>=0 and t[p-20:p-16]==b"PK\x06\x07"
    index=unpack_from("<4sLQL",t,p-20)[2]-(size-65536)
    ext=unpack_from("<4sQ2H2L4Q",t,index)
    assert ext[0]==b"PK\x06\x06"
    count,total,start=ext[7:10]
    assert total<2000
    cd,metadata=byte_range(name,start,start+total-1)
    j=0
    out={}
    for _ in range(count):
        y=unpack_from("<4s6H3L5H2L",cd,j)
        assert y[0]==b"PK\x01\x02"
        a,b,c=y[10:13]
        member=cd[j+46:j+46+a].decode("utf-8")
        extra=cd[j+46+a:j+46+a+b]
        j+=46+a+b+c
        unpacked,packed,p=y[9],y[8],y[16]
        if 0xffffffff in (unpacked,packed,p):
            k,length=unpack_from("<HH",extra)
            assert k==1
            ticks=iter(unpack_from("<"+"Q"*(length//8),extra,4))
            unpacked,packed,p=(next(ticks) if x==0xffffffff else x for x in (unpacked,packed,p))
        out[member]={"uncompressed":unpacked,"compressed":packed,"header_offset":p,"crc":y[7]}
    assert j==len(cd)
    return name,{"tail":tail,"directory":metadata,"members":out}


def member(key,name,entry):
    p=entry["header_offset"]
    h,hm=byte_range(key,p,p+29)
    assert h[:4]==b"PK\x03\x04"
    a,b=unpack_from("<HH",h,26)
    off=p+30+a+b
    assert entry["compressed"]<90_000
    c,cm=byte_range(key,off,off+entry["compressed"]-1)
    obj=decompress(c,-15)
    assert len(obj)==entry["uncompressed"] and crc32(obj)==entry["crc"]
    receipt={"name":name,"header":hm,"payload":cm}
    if name.endswith(".csv"):
        return receipt,flight_lines(obj)
    with Image.open(BytesIO(obj)) as im:
        im.load()
        return receipt|{"decoded_size":im.size},None


def flight_lines(data):
    source=list(csv.reader(StringIO(data.decode("utf-8-sig")),delimiter=";"))
    assert any("MESZ" in " ".join(row) for row in source)
    groups={}
    group=""
    for row in source:
        if row[0].startswith("12.07.2022"):
            group=row[0].split(":")[0].split()[-1]
            groups[group]=[]
        if not row[0].strip().isdigit():
            continue
        start=datetime.fromisoformat("2022-07-12T"+row[2]+"+02:00").astimezone(timezone.utc)
        h,m,s=map(int,row[3].split(":"))
        if "Akkuwechsel" not in row[4]:
            groups[group].append((start,start+timedelta(hours=h,minutes=m,seconds=s)))
    return groups


def official(item):
    label,(a,b)=item
    data,meta=get(CMR,{"collection_concept_id":"C2709161906-ASF",
                       "temporal":a+","+b,"bounding_box":"8.70,53.79,9.14,53.96","page_size":30})
    rows=json.loads(data)["items"]
    assert meta["http"]==200 and len(rows)<30
    out=[]
    for row in rows:
        u=row["umm"]
        cc=u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        ps=[Polygon([(p["Longitude"],p["Latitude"]) for p in q["Boundary"]["Points"]]) for q in cc]
        loc=[k for k,p in LOC.items() if any(g.covers(Point(p)) for g in ps)]
        if loc:
            out.append({"name":u["GranuleUR"],"concept":row["meta"]["concept-id"],
                        "official_intervals":u["TemporalExtent"]["RangeDateTime"],"fixed_points":loc})
    return label,meta|{"rows":out}


def nbs(day):
    head=NBS+"fileServer/nbsArchive/S1A/2022/07/"+day+"/IW/"+MET_RAW[day]+".zip"
    b,m=get(head,window=(0,63))
    catalog=NBS+"catalog/nbsArchive/S1A/2022/07/"+day+"/IW/catalog.xml"
    p,c=get(catalog)
    return day,{"archive_range":m|{"zip_magic":b.startswith(b"PK\x03\x04")},
                "catalogue":c|{"expected_parent_listed":(MET_RAW[day]+".zip").encode() in p}}


def geotiff(key):
    p,m=byte_range(key,0,131071)
    assert p[:4]==b"PK\x03\x04"
    a,b=unpack_from("<HH",p,26)
    t=decompressobj(-15).decompress(p[30+a+b:],131072)
    assert t[:4]==b"II+\0"
    offset=unpack_from("<Q",t,8)[0]
    return m|{"confirmed_big_tiff":True,"uncompressed_prefix_bytes":len(t),
              "first_ifd_uncompressed_offset":offset,"geometry_decoded_from_prefix":offset<len(t)}


def run():
    with ThreadPoolExecutor(5) as pool:
        z=pool.map(zip_index,ZIP)
        b=pool.map(official,DAYS.items())
        n=pool.map(nbs,MET_RAW)
        indexed=dict(z)
        works=[(name,k,v) for name,doc in indexed.items() for k,v in doc["members"].items()
               if k.endswith("timing_flightlines.csv") or k.endswith("measurementtimes.JPG")]
        jobs=[pool.submit(member,*row) for row in works]
        t=pool.submit(geotiff,"20220720_Thw_Neufeld.zip")
        selected={}
        flights={}
        for k,job in zip(works,jobs):
            data,group=job.result()
            selected[k[1]]=data
            if group:
                flights=group
        bursts=dict(b)
        check=next(i for i in bursts["0712"]["rows"] if i["concept"]=="G2972238853-ASF")
        start,end=[datetime.fromisoformat(v.replace("Z","+00:00")) for v in
                   check["official_intervals"].values()]
        phases={key:{"utc_start":min(x[0] for x in intervals).isoformat(),
                     "utc_end":max(x[1] for x in intervals).isoformat(),"line_count":len(intervals)}
                for key,intervals in flights.items()}
        all_intervals=[i for group in flights.values() for i in group]
        later=min((a-end).total_seconds() for a,_ in all_intervals if a>end)
        shared=sum(a<=end and b>=start for a,b in all_intervals)
        assert shared==0
        return {"source_archives":indexed,"bounded_observations":selected,
                "otterndorf_flight_group_utc":phases,
                "otterndorf_intersecting_lines":shared,"otterndorf_nearest_later_line_seconds":later,
                "observed_neufeld_overview_window_Decimal_UTC_is_approximate":
                   ["2022-07-20T15:50:00Z","2022-07-20T17:44:00Z"],
                "official_focused_bursts":bursts,"MET_NBS_native_coverage_probe":dict(n),
                "neufeld_orthomosaic_prefix":t.result(),"new_independently_scoreable_water_km2":0,
                "independently_complete_ship_census_count":0,"new_native_scientific_echo_bytes":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")
