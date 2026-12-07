"""Audit two public Prince Rupert scientific cameras against an exact Umbra epoch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urljoin,urlsplit

from PIL import Image
import requests

ONC="https://data.oceannetworks.ca/"
PORT=ONC+"PrinceRupertPort"
STAC="https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/224090df-a9b9-4a6f-8527-c1567bc5dfd1/2024-05-29-18-18-25_UMBRA-05/2024-05-29-18-18-25_UMBRA-05.stac.v2.json"
TIMES=("2024-05-29T18:18:14.000685Z","2024-05-29T18:18:36.639022Z")
CAMS={"Ridley":23523,"Digby":23525}
START="2024-05-29T18:15:00.000Z"
END="2024-05-29T18:21:00.000Z"
VIDEO_PIECE_BYTES=1_499_864


def get(url,params=None,prefix=None,max_bytes=600_000):
    h={"Accept-Encoding":"identity"}
    if prefix:
        h["Range"]=f"bytes=0-{prefix-1}"
        max_bytes=prefix
    with requests.Session() as session:
        session.auth=lambda request:request
        with session.get(url,params=params,headers=h,timeout=(6,12),
                         stream=True,allow_redirects=False) as r:
            b=r.raw.read(max_bytes if prefix else max_bytes+1,decode_content=True)
            assert len(b)<=max_bytes
            meta={"url":r.url,"http":r.status_code,"bytes":len(b),
                  "sha256":sha256(b).hexdigest(),"content_range":r.headers.get("Content-Range")}
            return b,meta


def dt(s):
    return datetime.fromisoformat(s.replace("Z","+00:00"))


def archives(device, a,b,op):
    p={"deviceid":device,"startdate":a,"enddate":b,"startIndex":0,"numberofrecords":10,
       "operationtype":op}
    if op==9:
        p["dataProductFormatId"]=26
    data, meta=get(ONC+"DataFileService",p)
    assert meta["http"]==200
    j=json.loads(data)
    assert j["startIndex"]==0 and j["recordsReturned"]<10
    return meta,j["records"]


def public_port():
    raw,meta=get(PORT)
    s=raw.decode("utf-8","replace")
    root=re.search(r'"DIVE_HLS_STREAMER":"([^"]+)"',s)[1]
    src=re.search(r'<script[^>]+src="([^"]+princerupertport.min.js[^"]*)"',s)[1]
    script, js=get(src)
    core,cm=get(ONC+"onc-static/static/build/dmasCoreJs.js?rev=26.11.000")
    assert all(m["http"]==200 for m in (meta,js,cm))
    assert b"setCamera(413,23523)" in script and b"437,23525" in script
    assert b"getFilesByDateIncludePartials" in core and b"/playlist.m3u8" in script
    return root,{"page":meta,"public_player_script":js,"public_archive_only_js":cm,
                 "on_page_declares_northward_shipping_channel":b"looking north towards Digby Island" in raw}


def rest_block():
    p={"locationCode":"RISS","deviceCategoryCode":"VIDEOCAM","dateFrom":START,"dateTo":END}
    b,m=get(ONC+"api/archivefile/location",p)
    return m|{"error_codes":[e["errorCode"] for e in json.loads(b).get("errors",[])]}


def daylight(clip_url):
    b,meta=get(clip_url,prefix=VIDEO_PIECE_BYTES)
    assert meta["http"]==206 and b[0]==71 and len(b)==VIDEO_PIECE_BYTES
    proc=subprocess.run(["ffmpeg","-loglevel","error","-threads","1","-f","mpegts",
        "-i","pipe:0","-frames:v","1","-c:v","png","-f","image2pipe","pipe:1"],
        input=b,capture_output=True,check=True,timeout=16)
    with Image.open(BytesIO(proc.stdout)) as im:
        im.load()
        size=im.size
        values=im.convert("RGB").tobytes()
    return meta|{"decoded_size":size,"decoded_frame_sha256":sha256(values).hexdigest()}


def camera(job,root):
    name,device=job
    timeline,files=archives(device,START,END,8)
    _,day=archives(device,"2024-05-29T00:00:00.000Z","2024-05-30T00:00:00.000Z",9)
    vid,=[q for q in day if q["dataProductFormatId"]==26]
    stills=[q["dateFrom"] for q in files if q["dataProductFormatId"]==68]
    assert len(stills)==2 and vid["dateFrom"].endswith("00:00:00.000Z")
    bounds=list(map(dt,TIMES))
    offsets=[(t-bounds[0]).total_seconds() if t<bounds[0] else
             (t-bounds[1]).total_seconds() if t>bounds[1] else 0 for t in map(dt,stills)]
    master=root+vid["fullPath"]+"/"+vid["filename"]+"/playlist.m3u8"
    raw,mm=get(master,max_bytes=15_000)
    assert mm["http"]==200 and raw.startswith(b"#EXTM3U")
    playlist=urljoin(master,raw.decode().strip().splitlines()[-1])
    raw,pm=get(playlist,max_bytes=15_000)
    assert pm["http"]==200
    body=raw.decode()
    pieces=[q for q in body.splitlines() if q and not q.startswith("#")]
    seconds=[float(x) for x in re.findall(r"#EXTINF:([0-9.]+)",body)]
    assert pieces and len(pieces)==len(seconds)
    # Third/fourth tiles are nearby on the archive's playback time axis, not proven UTC.
    p=urljoin(playlist,pieces[3])
    assert urlsplit(p).hostname==urlsplit(master).hostname
    prefix=daylight(p)
    return name,{"timestamped_photograph_directory":timeline,
                 "still_clock_utc":sorted(stills),"edge_offsets_s":sorted(offsets),
                 "direct_photographs_in_radar_window":sum(x==0 for x in offsets),
                 "daily_archive_filename":vid["filename"],"daily_archive_bytes":vid["unCompressedSize"],
                 "archive_utc_bounds":[vid["dateFrom"],vid["dateTo"]],
                 "master":mm,"media_playlist":pm,"media_segment_count":len(pieces),
                 "playback_seconds":round(sum(seconds),6),
                 "has_hls_absolute_frame_clock":"#EXT-X-PROGRAM-DATE-TIME" in body,
                 "first_decoded_frame_of_segment_3":prefix}


def radar():
    data,meta=get(STAC)
    j=json.loads(data)
    date=j["properties"]["datetime"]
    assert meta["http"]==200 and date.startswith("2024-05-29T18:18:25")
    return meta|{"stac_record":j["id"],"absolute_granted_time_center":date,
                 "nominal_bbox":j["bbox"],"published_prior_actual_CPHDecho_window":TIMES}


def run():
    with ThreadPoolExecutor(4) as pool:
        port=pool.submit(public_port)
        stac=pool.submit(radar)
        remote=pool.submit(rest_block)
        root,pm=port.result()
        scans=dict(pool.map(lambda x:camera(x,root),CAMS.items()))
        r=stac.result()
        denied=remote.result()
    return {"published_port":pm,"umbra_exact_stac":r,"archive_auth_control":denied,
            "onc_cameras":scans,"new_independently_scoreable_water_km2":0,
            "explicitly_validated_census_repeats":0,"new_raw_echo_science_bytes":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")
