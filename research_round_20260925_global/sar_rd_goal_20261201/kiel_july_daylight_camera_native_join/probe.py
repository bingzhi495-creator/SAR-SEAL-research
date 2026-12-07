"""Read bounded AV1 key samples from published video dates and compute a reproducible receipt."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import json
import struct
import subprocess

from PIL import Image
import requests
from urllib3.exceptions import HTTPError

CAM = "https://www.camspotting.de/"
NBS = "https://nbstds.met.no/thredds/"
PARENTS = {
    "EB63": "S1C_IW_RAW__0SDV_20260702T170008_20260702T170040_008367_0108E3_EB63",
    "3840": "S1C_IW_RAW__0SDV_20260704T053208_20260704T053241_008389_010999_3840",
    "F445": "S1D_IW_RAW__0SDV_20260708T170037_20260708T170109_003585_0065F9_F445",
    "C6D5": "S1D_IW_RAW__0SDV_20260710T053222_20260710T053254_003607_0066B9_C6D5",
    "A9F3": "S1C_IW_RAW__0SDV_20260714T170008_20260714T170041_008542_010E90_A9F3",
}
BANDS = {
    "02":("17:00:00","17:00:59"),
    "04":("05:32:00","05:32:59"),
    "08":("16:59:55","17:01:20"),
    "10":("05:32:09","05:33:05"),
    "14":("17:00:00","17:01:00"),
}
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
LOC = {"Harbor":(10.14237,54.32335),"Inner_fjord":(10.1457,54.3283),"Locks":(10.146,54.367)}
MARKS = {
    "hafen":(122803,["first","last_before_17180","first_after_17180"]),
    "panorama":(72507,["first","last_before_10750","first_after_10750"]),
    "hafenhaus":(9907,["first","last_before_913","first_after_913"]),
}


def read(url,n,offset=None,params=None):
    headers={"Accept-Encoding":"identity"}
    if offset is not None:
        headers["Range"]=f"bytes={offset}-{offset+n-1}"
    for attempt in range(3):
        try:
            with requests.Session() as s:
                s.auth=lambda req:req
                if offset is not None and "camspotting.de" in url:
                    s.trust_env=bool(attempt%2)
                with s.get(url,params=params,headers=headers,timeout=(6,11),stream=True) as r:
                    b=r.raw.read(n if offset is not None else n+1,decode_content=True)
                    assert len(b)<=n
                    m={"url":r.url,"status":r.status_code,"bytes":len(b),"sha256":sha256(b).hexdigest()}
                    if offset is not None:
                        m["content_range"]=r.headers.get("Content-Range")
                        assert r.status_code==206 and len(b)==n
                        assert (r.headers.get("Content-Range") or "").startswith(f"bytes {offset}-{offset+n-1}/")
                    else:
                        assert r.status_code==200
                    return b,m
        except (requests.RequestException,HTTPError,OSError,AssertionError):
            if attempt==2:
                raise RuntimeError(f"Bounded read did not complete for {url}") from None


def media_url(day,camera):
    return f"{CAM}{camera}/film/2026/2026_07_{day}_{camera}.mp4"


def archive_index():
    from bs4 import BeautifulSoup
    import re
    b,m=read("https://www.kielmonitor.de/video/",1_000_000)
    soup=BeautifulSoup(b,"html.parser")
    choices=dict((int(i),v) for i,v in re.findall(r"var availableDates_(\d+)\s*=\s*(\[[^;]+\])",b.decode("utf8")))
    camera_days={}
    for id,label in ((2,"panorama"),(3,"hafen"),(8,"hafenhaus")):
        t=json.loads(choices[id])
        assert all("2026-07-"+d in t for d in BANDS)
        camera_days[label]={"start":t[0],"last":t[-1],"days":len(t),
                            "selected_dates_in_calendar":list(BANDS)}
        assert soup.select_one("#video"+str(id)+" source")["src"].startswith(CAM+label+"/film")
    return m|{"calendar":camera_days}


def coverage(day):
    from shapely.geometry import Point,Polygon
    a,b=BANDS[day]
    p={"collection_concept_id":"C2709161906-ASF","bounding_box":"10.08,54.31,10.24,54.43",
       "temporal":f"2026-07-{day}T{a}Z,2026-07-{day}T{b}Z","page_size":28}
    body,m=read(CMR,220_000,params=p)
    matched=[]
    for row in json.loads(body)["items"]:
        doc=row["umm"]
        geom=doc["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        polys=[Polygon([(z["Longitude"],z["Latitude"]) for z in q["Boundary"]["Points"]]) for q in geom]
        hits=[k for k,v in LOC.items() if any(q.covers(Point(v)) for q in polys)]
        if len(hits)==3:
            matched.append({"id":row["meta"]["concept-id"],"name":doc["GranuleUR"],
                            "time":doc["TemporalExtent"]["RangeDateTime"],"landmarks":hits})
    assert matched
    return day,m|{"matching_light_bursts":matched}


def raw(pair):
    key,name=pair
    day=name.split("_")[5][6:8]
    directory=f"nbsArchive/{name[:3]}/2026/07/{day}/IW/"
    b,m=read(NBS+"catalog/"+directory+"catalog.xml",170_000)
    assert name.encode()+b".zip" in b
    prefix,rec=read(NBS+"fileServer/"+directory+name+".zip",512,offset=0)
    assert prefix.startswith(b"PK\x03\x04")
    return key,{"directory":m,"zip_candidate":rec|{"format":"ZIP"}}


def prefix(pair):
    day,cam=pair
    b,m=read(media_url(day,cam),1024,offset=0)
    assert b[4:8]==b"ftyp" and b[36:40]==b"moov"
    return f"2026-07-{day}/{cam}",m|{"MP4_format":"ftyp","moov_bytes":struct.unpack_from(">I",b,32)[0]}


def box(blob,start,stop,name):
    p=start
    while p+8<=stop:
        n,t=struct.unpack_from(">I4s",blob,p)
        assert 8<=n<=stop-p
        if t==name:
            return p+8,p+n
        p+=n
    raise ValueError(f"Missing {name} box")


def table(blob,index,width):
    count=struct.unpack_from(">I",blob,index+4)[0]
    return list(struct.iter_unpack(">"+"I"*width,blob[index+8:index+8+count*width*4]))


def movie(blob):
    moov=box(blob,0,len(blob),b"moov")
    trak=box(blob,*moov,b"trak")
    mdia=box(blob,*trak,b"mdia")
    mdhd,_=box(blob,*mdia,b"mdhd")
    assert blob[mdhd]==0
    scale,duration=struct.unpack_from(">II",blob,mdhd+12)
    minf=box(blob,*mdia,b"minf")
    stbl=box(blob,*minf,b"stbl")
    stsd,end=box(blob,*stbl,b"stsd")
    av01,_=box(blob,stsd+8,end,b"av01")
    w,h=struct.unpack_from(">HH",blob,av01+24)
    assert w>0 and h>0
    delta=table(blob,box(blob,*stbl,b"stts")[0],2)
    count=sum(k for k,_ in delta)
    position=list(zip(range(count),zip())) if count==0 else []
    assert not position
    offsets=[]
    pos=0
    for n,d in delta:
        offsets.extend(pos+i*d for i in range(n))
        pos+=n*d
    sn,_=box(blob,*stbl,b"stsz")
    fixed,samples=struct.unpack_from(">II",blob,sn+4)
    sizes=[fixed]*samples if fixed else list(struct.unpack_from(f">{samples}I",blob,sn+12))
    assert len(offsets)==len(sizes)
    c=table(blob,box(blob,*stbl,b"stsc")[0],3)
    chunk=table(blob,box(blob,*stbl,b"stco")[0],1)
    sync=[v-1 for (v,) in table(blob,box(blob,*stbl,b"stss")[0],1)]
    starts=[]
    i=k=0
    for chunk_i,(offset,) in enumerate(chunk,1):
        if k+1<len(c) and c[k+1][0]==chunk_i:
            k+=1
        for _ in range(c[k][1]):
            starts.append(offset)
            offset+=sizes[i]
            i+=1
    assert len(starts)==len(sizes)==count
    return {"timescale":scale,"duration":duration/scale,"samples":count,"starts":starts,"sizes":sizes,
            "time_offsets":offsets,"sync":sync,"width":w,"height":h}


def frame(url,index,q):
    size,offset=(index[x][q] for x in ("sizes","starts"))
    assert size<1_500_000
    content,m=read(url,size,offset=offset)
    header=struct.pack("<4sHH4sHHIIII",b"DKIF",0,32,b"AV01",index["width"],index["height"],30,1,1,0)
    iframe=header+struct.pack("<IQ",len(content),0)+content
    process=subprocess.run(["ffmpeg","-loglevel","error","-f","ivf","-i","pipe:","-vframes","1",
                            "-f","image2pipe","-vcodec","mjpeg","-threads","1","pipe:"],
                           input=iframe,check=True,capture_output=True,timeout=12)
    with Image.open(BytesIO(process.stdout)) as f:
        f.load()
        pic=f.copy()
    assert pic.size==(index["width"],index["height"])
    return pic,m|{"index":q,"playback_time_s":round(index["time_offsets"][q]/index["timescale"],6),
                  "dimensions":pic.size}


def images(probe_dir=None):
    result={}
    for camera,(index_size,selectors) in MARKS.items():
        url=media_url("02",camera)
        b,m=read(url,32+index_size,offset=0)
        k=movie(b)
        rec=[]
        for choice in selectors:
            if choice=="first":
                q=k["sync"][0]
            elif choice.startswith("last_before_"):
                q=max(x for x in k["sync"] if x<=int(choice.rsplit("_",1)[1]))
            else:
                q=min(x for x in k["sync"] if x>=int(choice.rsplit("_",1)[1]))
            image,receipt=frame(url,k,q)
            if probe_dir:
                image.thumbnail((1280,800))
                image.save(probe_dir/f"kiel_read_{camera}_{q}.jpg")
            rec.append(receipt)
        result[camera]={"movie_index":m,"samples":k["samples"],"duration_s":k["duration"],
                        "selected_keyframes":rec}
    return result


def run(probe_dir):
    with ThreadPoolExecutor(10) as pool:
        landing=pool.submit(archive_index)
        b=pool.map(coverage,BANDS)
        a=pool.map(raw,PARENTS.items())
        v=pool.map(prefix,[(d,c) for d in BANDS for c in MARKS])
        frames=pool.submit(images,probe_dir)
        return {"archive_calendar":landing.result(),"local_bursts":dict(b),"raw_prefixes":dict(a),
                "daily_MP4_prefixes":dict(v),"same_date_AV1_frames":frames.result(),
                "new_native_scientific_bytes":0,"new_independently_scoreable_area_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--temporary-previews",type=Path)
    args=cli.parse_args()
    args.receipt.write_text(json.dumps(run(args.temporary_previews),indent=2)+"\n",encoding="utf8")
