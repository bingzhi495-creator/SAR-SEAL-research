"""Read the near-burst Panorama and Hafenhaus groups, using the published sample index."""
from pathlib import Path
import argparse, io, json, struct, subprocess
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from probe import read, media_url, movie

GROUPS={"panorama":(72507,10719,9),"hafenhaus":(9907,913,4)}
def run(item, preview):
    cam,(idxlen,start,count)=item
    url=media_url("02",cam)
    b,m=read(url,idxlen+32,offset=0)
    d=movie(b)
    assert start in d["sync"]
    header=struct.pack("<4sHH4sHHIIII",b"DKIF",0,32,b"AV01",d["width"],d["height"],30,1,count,0)
    offset=d["starts"][start]
    end=d["starts"][start+count-1]+d["sizes"][start+count-1]
    size=end-offset
    assert 0<size<2_000_000
    payload,meta=read(url,size,offset=offset)
    packed=[header]
    for j in range(start,start+count):
        left=d["starts"][j]-offset
        n=d["sizes"][j]
        packed+=[struct.pack("<IQ",n,j-start),payload[left:left+n]]
    p=subprocess.run(["ffmpeg","-loglevel","error","-f","ivf","-i","pipe:","-vsync","0",
                      "-f","image2pipe","-vcodec","mjpeg","-threads","1","pipe:"],
                     input=b"".join(packed),check=True,capture_output=True,timeout=12)
    streams=p.stdout.split(b"\xff\xd8")[1:]
    assert len(streams)==count
    frames=[]
    for j,k in enumerate(streams,start):
        with Image.open(io.BytesIO(b"\xff\xd8"+k)) as img:
            img.load()
            assert img.size==(d["width"],d["height"])
            frames.append({"AV1_sample":j,"playback_s":d["time_offsets"][j]/d["timescale"],"dimensions":img.size})
            if preview:
                img.thumbnail((1800,1000))
                img.save(preview/f"kiel_target_{cam}_{j}.jpg")
    return cam,{"fixed_cohort":"2026-07-02","mp4_index":m,"AV1_range":meta,"decoded":frames}

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--temporary-previews",type=Path)
    a=cli.parse_args()
    with ThreadPoolExecutor(2) as p:
        receipt=dict(p.map(lambda item:run(item,a.temporary_previews),GROUPS.items()))
    a.receipt.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
