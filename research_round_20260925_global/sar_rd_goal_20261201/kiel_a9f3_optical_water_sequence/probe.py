"""Read registered Kiel civilian water image sequence with bounded AV1 ranges."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import struct
import subprocess

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
START, STOP = 10713-12, 10713+13
CAP = 1_800_000
SIZE = (420,96)


def bracket(pre,post,lo,hi):
    if not pre<lo<=hi<post:
        raise ValueError("Optical labels do not bracket the radar interval")
    mid = min(max((pre+post)/2,lo),hi)
    return {"symmetric_exposure_error_limit_seconds":min(lo-pre,post-hi),
            "max_nearest_nominal_gap_seconds":min(mid-pre,post-mid)}


def extract():
    reader = runpy.run_path(str(ROOT/"kiel_july_daylight_camera_native_join/probe.py"))
    url = reader["media_url"]("14","st-nikolai")
    idx,meta = reader["read"](url,72251,offset=0)
    m = reader["movie"](idx)
    first = max(i for i in m["sync"] if i<=START)
    a = m["starts"][first]
    b = m["starts"][STOP-1]+m["sizes"][STOP-1]
    if not 0 < b-a < CAP:
        raise ValueError("Fixed optical video read exceeds its registered budget")
    parts = [reader["read"](url,min(64_000,b-i),offset=i)[0] for i in range(a,b,64_000)]
    block = b"".join(parts)
    out = [struct.pack("<4sHH4sHHIIII",b"DKIF",0,32,b"AV01",m["width"],m["height"],30,1,STOP-first,0)]
    for i in range(first,STOP):
        start, length = m["starts"][i]-a,m["sizes"][i]
        out.extend((struct.pack("<IQ",length,i-first),block[start:start+length]))
    decode = subprocess.run(["ffmpeg","-loglevel","error","-f","ivf","-i","pipe:","-vsync","0",
                             "-f","image2pipe","-vcodec","mjpeg","-threads","1","pipe:"],
                             input=b"".join(out),check=True,capture_output=True,timeout=30)
    data=decode.stdout.split(b"\xff\xd8")[1:]
    # JPEG restart bytes are escaped inside entropy streams.
    if len(data)!=STOP-first:
        raise ValueError("Expected original frame count differs from decoded video")
    samples = []
    for i,frame in enumerate(data,first):
        if i>=START:
            with Image.open(BytesIO(b"\xff\xd8"+frame)) as im:
                im.load()
                if im.size!=(1920,1080):
                    raise ValueError("Recorded camera dimensions changed")
                samples.append((i,im.copy()))
    return samples,{"MP4_index":meta,"AV1_range_inclusive":[a,b-1],"AV1_bytes":len(block),
                    "AV1_sha256":sha256(block).hexdigest(),"dependency_frame_start":first,
                    "decoded_frames":len(data),"inspected_indices_inclusive":[START,STOP-1]}


def observations(samples, shape, inspection):
    source = shape["separately_outlined_10713_visual_candidate_only"]
    width,height=source["manual_display_size"]
    size=tuple(source["frame_size"])
    points=[(round(x*size[0]/width),round(y*size[1]/height)) for x,y in source["vertices_display_xy"]]
    mask=Image.new("1",size,0)
    ImageDraw.Draw(mask).polygon(points,fill=1)
    box=mask.getbbox()
    select=np.asarray(mask,dtype=bool)
    result=[];previous=None;tiles=[]
    for index,im in samples:
        gray=np.asarray(im.convert("L"))
        vals=gray[select].astype(float)
        out={"sample":index,"roi_luma_p05_p50_p95":[float(a) for a in np.percentile(vals,(5,50,95))]}
        if previous is not None:
            delta=np.abs((vals-np.median(vals))-(previous-np.median(previous)))
            out["from_preceding_luma_robust_delta_p50_p95"]=[float(a) for a in np.percentile(delta,(50,95))]
        previous=vals
        result.append(out)
        left,top,right,bottom=box
        margin=(max(0,left-18),max(0,top-29),min(size[0],right+18),min(size[1],bottom+40))
        v=im.crop(margin)
        v.thumbnail((SIZE[0],69))
        label=im.crop((560,1040,960,1080)).resize((300,30))
        if inspection:
            # Display only the preregistered civilian ROI with a narrow margin.
            ImageDraw.Draw(v).polygon([((x-margin[0])*v.width/(margin[2]-margin[0]),
                                      (y-margin[1])*v.height/(margin[3]-margin[1])) for x,y in points],
                                      outline=(49,230,187),width=1)
            if 10709 <= index <= 10717:
                panel=im.crop(margin).resize(((margin[2]-margin[0])*2,(margin[3]-margin[1])*2))
                ImageDraw.Draw(panel).polygon([((x-margin[0])*2,(y-margin[1])*2) for x,y in points],
                                              outline=(49,230,187),width=2)
                panel.save(inspection.parent/f"roi_{index}.png", "PNG")
        tiles.append((index,v,label))
    return result,tiles,int(select.sum())


def contact_sheet(tiles, path):
    rows=5
    atlas=Image.new("RGB",(SIZE[0]*rows,(SIZE[1]+20)*rows),(239,232,218))
    for i,(index,scene,c) in enumerate(tiles):
        x=(i%rows)*SIZE[0]
        y=(i//rows)*(SIZE[1]+20)
        atlas.paste(scene,(x,y+17))
        atlas.paste(c,(x+90,y+85))
        ImageDraw.Draw(atlas).text((x+6,y+2),str(index),fill=(20,20,20))
    atlas.save(path,"PNG")


def run(target):
    shape=json.loads((ROOT/"kiel_a9f3_optical_geometry/receipt.json").read_bytes())
    samples,source=extract()
    stats,tiles,count=observations(samples,shape,target)
    if target:
        contact_sheet(tiles,target)
    return {"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "public_source":source,"native_roi_pixels":count,"frame_measurements":stats,
            "exposure_clock_calibrated":False,"camera_earth_projection_calibrated":False,
            "independently_scoreable_km2":0}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--temporary-contact-sheet",type=Path)
    a=p.parse_args()
    with a.output.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(run(a.temporary_contact_sheet),indent=2,allow_nan=False)+"\n")
