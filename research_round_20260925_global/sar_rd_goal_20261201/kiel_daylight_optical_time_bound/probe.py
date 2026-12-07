"""Resolve the two archived input views of the Kiel daylight panorama."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import subprocess

from bs4 import BeautifulSoup
import cv2
import numpy as np
from PIL import Image

BASE=Path(__file__).resolve().parent.parent/"kiel_july_daylight_camera_native_join"/"probe.py"
spec=importlib.util.spec_from_file_location("kiel_archive_reader",BASE)
reader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
SOURCES={
    "panorama":("https://www.kielmonitor.de/webcam/panorama/","zweier AXIS M1045-LW"),
    "left":("https://www.kielmonitor.de/webcam/kaikamkiel/","der linke Teil des Hafenpanoramas"),
    "right":("https://www.kielmonitor.de/webcam/st-nikolai/","der rechte Teil des Hafenpanoramas"),
    "hafenhaus":("https://www.kielmonitor.de/webcam/hafenhaus/","51 Metern Höhe"),
    "howto":("https://www.kielmonitor.de/howto-timelapse/","Datum und Uhrzeit als Namen"),
}
VIDEOS={"panorama":72507,"kaikamkiel":71298,"st-nikolai":72783}
GROUP_START=10719
COUNT=9


def source(item):
    kind,(url,keyword)=item
    body,m=reader.read(url,600_000)
    text=" ".join(BeautifulSoup(body,"html.parser").stripped_strings)
    assert keyword in text
    live_metadata={}
    for location in re.findall(r"54\.32\d{4,},\s*10\.13\d{4,}",body.decode("utf8")):
        live_metadata["public_map_coordinate"]=[float(v) for v in location.split(",")]
        break
    if kind=="howto":
        live_metadata.update({"server_polls_image": "Wget" in text,
                              "archive_filename_from_system_date": "date +%F_%H-%M-%S" in text,
                              "clock_or_NTP_calibration_listed":bool(re.search(r"\b(NTP|PTP|GPS)\b",text))})
    return kind,m|live_metadata


def decode(video, clock_previews=None):
    camera,index_length=video
    url=reader.media_url("02",camera)
    raw,h=reader.read(url,index_length+32,offset=0)
    k=reader.movie(raw)
    assert GROUP_START in k["sync"]
    end=GROUP_START+COUNT
    start_offset=k["starts"][GROUP_START]
    end_offset=k["starts"][end-1]+k["sizes"][end-1]
    assert 0<end_offset-start_offset<800_000
    data,m=reader.read(url,end_offset-start_offset,offset=start_offset)
    video_header=struct.pack("<4sHH4sHHIIII",b"DKIF",0,32,b"AV01",k["width"],k["height"],30,1,COUNT,0)
    packet=[video_header]
    for j in range(GROUP_START,end):
        a,n=k["starts"][j]-start_offset,k["sizes"][j]
        packet.extend((struct.pack("<IQ",n,j-GROUP_START),data[a:a+n]))
    out=subprocess.run(["ffmpeg","-loglevel","error","-f","ivf","-i","pipe:","-vsync","0",
                         "-f","image2pipe","-vcodec","mjpeg","-threads","1","pipe:"],
                        input=b"".join(packet),capture_output=True,check=True,timeout=15)
    frames=[]
    for j,payload in enumerate(out.stdout.split(b"\xff\xd8")[1:],GROUP_START):
        with Image.open(BytesIO(b"\xff\xd8"+payload)) as im:
            im.load()
            if clock_previews and j in (10722,10723,10724):
                w,h=im.size
                stamp=im.crop((0,h-50,min(w,1200),h))
                stamp.resize((2*stamp.width,2*stamp.height)).save(clock_previews/f"kbound_{camera}_{j}.png")
            frames.append(np.asarray(im.convert("L")).copy())
    assert len(frames)==COUNT
    return camera,{"movie_metadata":h,"range":m,"image_shape":list(frames[0].shape),
                  "sample_start":GROUP_START,"sample_count":COUNT},frames


def registration(source,target):
    sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.012)
    a,da=sift.detectAndCompute(source,None)
    b,db=sift.detectAndCompute(target,None)
    matched=[m for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance<.74*n.distance]
    assert len(matched)>=25
    src=np.float32([a[m.queryIdx].pt for m in matched])
    dst=np.float32([b[m.trainIdx].pt for m in matched])
    cv2.setRNGSeed(1763)
    homography,inliers=cv2.findHomography(src,dst,cv2.RANSAC,2)
    inliers=inliers.ravel().astype(bool)
    prediction=cv2.perspectiveTransform(src[:,None],homography)[:,0]
    resid=np.linalg.norm(prediction-dst,axis=1)[inliers]
    return homography,{"inliers":int(inliers.sum()),"median_residual_px":round(float(np.median(resid)),3)}


def highpass(a):
    a=a.astype(np.float32)
    return cv2.GaussianBlur(a,(0,0),1.3)-cv2.GaussianBlur(a,(0,0),7.5)


def compare(camera,views,panorama):
    left=camera=="kaikamkiel"
    crop=slice(0,960) if left else slice(960,1920)
    joined=[x[:,crop].copy() for x in panorama]
    h,stats=registration(views[4],joined[4])
    size=(960,578)
    mapped=[cv2.warpPerspective(x,h,size,flags=cv2.INTER_LINEAR) for x in views]
    mask=cv2.warpPerspective(np.ones(views[0].shape,np.uint8),h,size)>0
    y,x=np.indices(mask.shape)
    mask&=(x>=55)&(x<905)&(y>=72)&(y<250)
    assert mask.sum()>=10000
    optical=[highpass(frame)[mask] for frame in joined]
    single=[highpass(frame)[mask] for frame in mapped]
    p=np.array([v-np.mean(v) for v in optical])
    q=np.array([v-np.mean(v) for v in single])
    cc=(p@q.T)/(np.linalg.norm(p,axis=1)[:,None]*np.linalg.norm(q,axis=1)[None,:])
    row=cc[4]
    order=np.argsort(-row)
    stats.update({"sky_pixels":int(mask.sum()),"correlation":np.round(cc,6).tolist(),
                  "candidate_source_sample":GROUP_START+int(order[0]),
                  "rank_two_source_sample":GROUP_START+int(order[1]),
                  "top_minus_runner_up":round(float(row[order[0]]-row[order[1]]),6),
                  "nominal_composite_sample":GROUP_START+4,
                  "argmax_rows":[GROUP_START+int(v) for v in np.argmax(cc,axis=1)]})
    return stats


def run(clock_previews=None):
    with ThreadPoolExecutor(9) as pool:
        src=pool.map(source,SOURCES.items())
        ranges={k:(m,v) for k,m,v in pool.map(lambda z:decode(z,clock_previews),VIDEOS.items())}
        pages=dict(src)
    pano=ranges["panorama"][1]
    out={k:compare(k,ranges[k][1],pano) for k in ("kaikamkiel","st-nikolai")}
    return {"sources":pages,"receipts":{k:m for k,(m,_) in ranges.items()},
            "registered_halves_dynamic_sky":out,
            "absolute_exposure_uncertainty_calibrated":False,
            "independently_scoreable_water_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--temporary-clock-previews",type=Path)
    args=cli.parse_args()
    args.receipt.write_text(json.dumps(run(args.temporary_clock_previews),indent=2)+"\n",encoding="utf8")
