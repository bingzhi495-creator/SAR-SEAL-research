"""Bounded read of the two original July 14 Kiel views and the CDSE IW1 burst clock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
from hashlib import sha256

from PIL import Image

BASE=Path(__file__).resolve().parent.parent/"kiel_july_daylight_camera_native_join"/"probe.py"
spec=importlib.util.spec_from_file_location("kiel_archive_reader",BASE)
reader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
CAMS={"kaikamkiel":70914,"st-nikolai":72251}
START=10709
STOP=10717


def burst():
    p={"$filter":"BurstId eq 92683 and SwathIdentifier eq 'IW1' and "
       "ContentDate/Start gt 2026-07-14T16:59:00Z and ContentDate/Start lt 2026-07-14T17:01:00Z",
       "$top":12}
    b,m=reader.read("https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts",70_000,params=p)
    archive=json.loads(b)
    rows=archive["value"]
    assert len(rows)==2 and not archive.get("@odata.nextLink")
    assert {x["PolarisationChannels"] for x in rows}=={"VV","VH"}
    assert all("008542_010E90_DE88" in x["ParentProductName"] for x in rows)
    return m|{"original_fields":[{k:r[k] for k in ("Id","Name","ContentDate","ParentProductName","PolarisationChannels")} for r in rows]}


def camera(item,previews):
    name,index_length=item
    url=reader.media_url("14",name)
    index,m=reader.read(url,index_length,offset=0)
    q=reader.movie(index)
    assert START in q["sync"] and len(q["sizes"])>=STOP
    begin=q["starts"][START]
    end=q["starts"][STOP-1]+q["sizes"][STOP-1]
    assert end-begin<450_000
    reads=[]
    encoded=[]
    for off in range(begin,end,64_000):
        segment,metadata=reader.read(url,min(64_000,end-off),offset=off)
        reads.append(metadata)
        encoded.append(segment)
    b=b"".join(encoded)
    meta={"bytes":len(b),"sha256":sha256(b).hexdigest(),"requests":reads}
    ivf=[struct.pack("<4sHH4sHHIIII",b"DKIF",0,32,b"AV01",q["width"],q["height"],30,1,STOP-START,0)]
    for i in range(START,STOP):
        start,n=q["starts"][i]-begin,q["sizes"][i]
        ivf.extend((struct.pack("<IQ",n,i-START),b[start:start+n]))
    out=subprocess.run(["ffmpeg","-loglevel","error","-f","ivf","-i","pipe:","-vsync","0",
                         "-f","image2pipe","-vcodec","mjpeg","-threads","1","pipe:"],
                        input=b"".join(ivf),capture_output=True,check=True,timeout=15)
    frames=out.stdout.split(b"\xff\xd8")[1:]
    assert len(frames)==STOP-START
    for i,b in enumerate(frames,START):
        with Image.open(BytesIO(b"\xff\xd8"+b)) as im:
            im.load()
            assert im.size==(1920,1080)
            if previews:
                if i in range(10712,10716):
                    im.crop((560,1040,960,1080)).resize((1400,140)).save(previews/f"aa9_{name}_{i}.png")
                if i in (10712,10713,10714):
                    im.thumbnail((1000,600))
                    im.save(previews/f"aa9_scene_{name}_{i}.jpg")
    return name,{"index_read":m,"AV1_read":meta,"samples":list(range(START,STOP)),
                 "dimensions":(q["width"],q["height"])}


def run(previews):
    with ThreadPoolExecutor(3) as pool:
        cdse=pool.submit(burst)
        sources=dict(pool.map(lambda z:camera(z,previews),CAMS.items()))
        return {"CDSE_IW1_burst":cdse.result(),"unstitched_archived_views":sources,
                "origins_to_clock_utc_calibrated":False,"independently_scoreable_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--temporary-previews",type=Path)
    a=cli.parse_args()
    a.receipt.write_text(json.dumps(run(a.temporary_previews),indent=2)+chr(10),encoding="utf8")
