"""Read CID video indexes and bounded GOPs; decode frames entirely in memory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from struct import unpack_from
import subprocess

from PIL import Image
import numpy as np
import requests

CID = "https://nettkamera.cid.no"
MOSS = "https://www.moss-havn.no/webkamera"
CAMERAS = ("hortenHavn", "hortenFergeHavn", "hortenIndreHavn")
DATES = {"2026-12-05":("17:01:45.372392", "17:01:48.488615"),
         "2026-12-06":("16:53:46.466957", "16:53:49.552347")}
PREFIX = 65_536
GOP_LIMIT = 4_500_000
REVIEWED_LOCAL_MINUTES = {
    ("hortenHavn","2026-12-05"): ("18:01","18:01","18:02","18:02","18:03"),
    ("hortenFergeHavn","2026-12-05"): ("18:01","18:01","18:02","18:02","18:03"),
    ("hortenIndreHavn","2026-12-05"): ("18:01","18:01","18:02","18:02","18:03"),
    ("hortenHavn","2026-12-06"): ("17:52","17:53","17:53","17:54","17:54"),
    ("hortenFergeHavn","2026-12-06"): ("17:53","17:53","17:54","17:54","17:55"),
    ("hortenIndreHavn","2026-12-06"): ("17:52","17:53","17:53","17:54","17:54"),
}


def read(url, a=None, b=None, limit=70_000):
    headers={"Accept-Encoding":"identity"}
    if a is not None:
        if b-a+1 > GOP_LIMIT:
            raise ValueError("Requested range exceeds budget")
        headers["Range"]=f"bytes={a}-{b}"
        limit=b-a+1
    with requests.Session() as session:
        session.auth=lambda request:request
        with session.get(url,headers=headers,stream=True,allow_redirects=False,
                         timeout=(7,15)) as r:
            payload=r.raw.read(limit+1,decode_content=True)
            assert len(payload)<=limit
            if a is not None:
                assert r.status_code==206 and len(payload)==limit
                assert r.headers["Content-Range"].startswith(f"bytes {a}-{b}/")
            else:
                r.raise_for_status()
            return payload,{"url":r.url,"bytes":len(payload),"http":r.status_code,
                            "sha256":sha256(payload).hexdigest(),
                            "content_range":r.headers.get("Content-Range")}


def boxes(raw, start, stop):
    while start+8<=stop:
        n,k=unpack_from(">I4s",raw,start)
        if n<8:
            break
        yield k,start+8,start+n
        start+=n


def child(raw,k,a,b):
    node, = [(v,w) for q,v,w in boxes(raw,a,b) if q==k]
    return node


def u32(raw,p):
    return unpack_from(">I",raw,p)[0]


def media_index(raw):
    a,b=child(raw,b"moov",0,len(raw))
    a,b=child(raw,b"trak",a,b)
    a,b=child(raw,b"mdia",a,b)
    m,_=child(raw,b"mdhd",a,b)
    assert raw[m]==0
    timescale=u32(raw,m+12)
    a,b=child(raw,b"minf",a,b)
    a,b=child(raw,b"stbl",a,b)
    st={k:(i,j) for k,i,j in boxes(raw,a,b)}
    assert st.keys()>={b"stsd",b"stts",b"stss",b"ctts",b"stsc",b"stsz",b"stco"}
    s,e=st[b"stsd"]
    descriptor_start=s+8
    assert raw[descriptor_start+4:descriptor_start+8]==b"avc1"
    w,h=unpack_from(">HH",raw,descriptor_start+32)
    config,_=child(raw,b"avcC",descriptor_start+86,e)
    assert raw[config]==1 and raw[config+4]&3==3
    c=config+6
    params=[]
    for _ in range(raw[config+5]&31):
        k=unpack_from(">H",raw,c)[0]
        params.append(raw[c+2:c+2+k])
        c+=2+k
    pps=raw[c]
    c+=1
    for _ in range(pps):
        k=unpack_from(">H",raw,c)[0]
        params.append(raw[c+2:c+2+k])
        c+=2+k
    def table(name, columns):
        a,b=st[name]
        count=u32(raw,a+4)
        assert a+8+4*count*columns==b
        return [unpack_from(">"+"I"*columns,raw,a+8+4*j*columns) for j in range(count)]
    i,j=st[b"stsz"]
    assert u32(raw,i+4)==0
    n=u32(raw,i+8)
    lengths=unpack_from(">"+"I"*n,raw,i+12)
    chunks=[c[0] for c in table(b"stco",1)]
    chunk_counts=table(b"stsc",3)
    entries=[]
    sample=0
    for k,start in enumerate(chunks,1):
        samples=max(row for row in chunk_counts if row[0]<=k)[1]
        pos=start
        for length in lengths[sample:sample+samples]:
            entries.append((pos,length))
            pos+=length
        sample+=samples
    assert len(entries)==n
    (count,frame_duration), = table(b"stts",2)
    assert count==n
    composition=[delta for count,delta in table(b"ctts",2) for _ in range(count)]
    assert len(composition)==n
    timeline=[index*frame_duration+delta for index,delta in enumerate(composition)]
    keyframes=[s[0]-1 for s in table(b"stss",1)]+[n]
    pts0=min(timeline)
    return (w,h), n, timescale/frame_duration, entries, timeline, pts0, frame_duration, keyframes, params


def extract(job):
    cam, day, target_indices = job
    url=f"{CID}/{cam}/{day}/video/dayVideo.mp4"
    data, index_receipt=read(url,0,PREFIX-1)
    size,n,fps,entries,pts,origin,step,keyframes,params=media_index(data)
    present=[(time-origin)//step for time in pts]
    wanted={i for i,index in enumerate(present) if index in target_indices}
    assert len(wanted)==len(set(target_indices))
    groups=[(a,b) for a,b in zip(keyframes,keyframes[1:]) if any(a<=i<b for i in wanted)]
    output={}
    chunks=[]
    annex=b"\0\0\0\1"
    for a,b in groups:
        start=entries[a][0]
        stop=entries[b-1][0]+entries[b-1][1]-1
        payload, meta=read(url,start,stop)
        chunks.append(meta)
        h264=[annex+p for p in params]
        for offset,length in entries[a:b]:
            k=offset-start
            last=k+length
            while k<last:
                amount=u32(payload,k)
                assert 0<amount and k+4+amount<=last
                h264.append(annex+payload[k+4:k+4+amount])
                k+=4+amount
        proc=subprocess.run(["ffmpeg","-v","error","-f","h264","-i","pipe:0",
            "-pix_fmt","rgb24","-f","rawvideo","pipe:1"],input=b"".join(h264),capture_output=True,
            check=True,timeout=16)
        w,h=size
        nb=w*h*3
        assert len(proc.stdout)%nb==0
        selected=sorted((pts[i],present[i]) for i in range(a,b))
        assert len(proc.stdout)//nb==len(selected)
        for c,(_,index) in enumerate(selected):
            if index not in target_indices:
                continue
            piece=proc.stdout[c*nb:(c+1)*nb]
            frame=Image.frombytes("RGB",size,piece)
            output[index]=frame
    assert set(output)==set(target_indices)
    return {"camera":cam,"utc_date_requested":day,"mp4_frame_count":n,"encoded_fps":fps,
            "decoded_frame_size":size,"index_read":index_receipt,"payload_reads":chunks}, output


def frames_near_clock(day):
    time=datetime.fromisoformat(day+"T"+DATES[day][0])
    seconds=time.hour*3600+time.minute*60+time.second
    # Archive capture time is read from the overlay, never assumed from the encoded PTS.
    local_nominal=(seconds+3600)//30
    return [local_nominal-2,local_nominal-1,local_nominal,local_nominal+1,local_nominal+2]


def photo_stats(im):
    y=np.asarray(im.convert("L"))
    return {"luma_p5_p50_p95":np.percentile(y,[5,50,95]).tolist(),
            "pixels_below_16_fraction":round(float(np.mean(y<16)),6),
            "decoded_pixel_sha256":sha256(im.tobytes()).hexdigest()}


def check_moss():
    data,meta=read(MOSS)
    links=re.findall(rb'http://webcam\.moss-havn\.no:[0-9]+/mjpg/video\.mjpg',data)
    responses={}
    for link in links:
        url=link.decode("ascii")
        try:
            with requests.Session() as session:
                session.auth=lambda request:request
                with session.get(url,headers={"Range":"bytes=0-255"},stream=True,
                                 allow_redirects=False,timeout=(4,5)) as reply:
                    payload=reply.raw.read(256)
                    responses[url]={"http":reply.status_code,"bytes":len(payload),
                                    "content_type":reply.headers.get("Content-Type")}
        except requests.RequestException as error:
            responses[url]={"condition":type(error).__name__}
    return meta | {"page_marks_ferry_camera_out_of_service":bool(re.search(
        b"FERGELEIE.{0,60}midlertidig ute av drift",data,re.I)),
        "live_mjpeg_links":len(links),"bounded_live_endpoint_checks":responses}


def run(args):
    jobs=[(c,d,frames_near_clock(d)) for c in CAMERAS for d in DATES]
    if args.add_midnight_control:
        jobs.extend((c,"2026-12-06",[0, 1]) for c in CAMERAS[:2])
    with ThreadPoolExecutor(4) as pool:
        results=list(pool.map(extract,jobs))
        moss=check_moss()
    if args.preview:
        # Preview for inspection is an ephemeral local derivative, not a deliverable.
        from PIL import ImageDraw
        rows=[]
        for mn,frames in results:
            chosen = sorted(frames)
            tile=Image.new("RGB",(480*len(chosen),295),(22,22,22))
            label=ImageDraw.Draw(tile)
            for i,index in enumerate(chosen):
                f=frames[index].copy()
                f.thumbnail((478,271))
                tile.paste(f,(i*480,20))
                label.text((i*480+4,3),f"{mn['camera']} {mn['utc_date_requested']} frame {index}")
            rows.append(tile)
        sheet=Image.new("RGB",(max(i.width for i in rows),sum(i.height for i in rows)))
        y=0
        for tile in rows:
            sheet.paste(tile,(0,y))
            y+=tile.height
        sheet.save(args.preview)
    observations=[]
    for m,frames in results:
        control=len(frames)==2
        local=("00:00","00:00") if control else REVIEWED_LOCAL_MINUTES[(m["camera"],m["utc_date_requested"])]
        stats={i:photo_stats(frames[i]) | {"prior_visually_transcribed_local_minute":minute}
               for i,minute in zip(sorted(frames),local)}
        observations.append(m | {"sampling_group":"midnight_control" if control else "near_burst",
                                 "frames":stats})
    total=sum(a["index_read"]["bytes"]+sum(c["bytes"] for c in a["payload_reads"])
              for a in observations)
    return {"searched_radar_clocks_utc":DATES,"moss_public_port_camera":moss,
            "horten_archive_reads":observations,"archive_media_range_bytes_total":total,
            "official_optical_census_water_km2":0,"independently_scoreable_water_km2":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--preview",type=Path)
    p.add_argument("--add-midnight-control",action="store_true")
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a),indent=2)+"\n",encoding="utf-8")
