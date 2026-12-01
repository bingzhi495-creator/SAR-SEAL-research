"""Collect a public historical GRD SAFE, the single author's weight, and pinned inference sources."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
import argparse
import hashlib
import json
import os
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = HERE/"private"
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession, write_atomic

SCENE = "S1A_IW_GRDH_1SDV_20240403T052438_20240403T052503_053265_0674B9_F83B"
AWS = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/4/3/IW/DV/"+SCENE+"/"
COMMIT = "558c15a979f889851b86a797518268944866e820"
WEIGHT = "val_only_TimmUnet_resnet34_77_xview"
GIT = "https://raw.githubusercontent.com/selimsef/xview3_solution/"+COMMIT+"/"
SNAP = "https://step.esa.int/downloads/14.0/installers/esa-snap_sentinel_linux-14.0.0.sh"
SNAP_DIGEST = "786ce26a464ce32aef133af25b81281ad1b0af320e3614c0b465939fffbb4ee6"


def reply(url, **kwargs):
    for attempt in range(4):
        try:
            with PublicSession() as s:
                r=s.get(url,timeout=(20,100),**kwargs)
                r.raise_for_status()
                return r
        except OSError:
            if attempt == 3:
                raise


def ranged(url,dest,expected=None,digest=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    chunks = dest.parent/(dest.name+".parts")
    chunks.mkdir(exist_ok=True)
    info = reply(url,headers={"Range":"bytes=0-0"},params={"check":"length"})
    length = int(info.headers["Content-Range"].split("/")[-1])
    if expected and expected!=length:
        raise ValueError("Unexpected asset length")
    if not dest.exists():
        block_size=4<<20
        def piece(i):
            end=min(i+block_size,length)-1
            part=chunks/str(i)
            if part.is_file() and part.stat().st_size==end-i+1:
                return part
            block=reply(url,headers={"Range":f"bytes={i}-{end}"},params={"chunk":str(i)})
            if block.status_code!=206 or block.headers.get("Content-Range")!=f"bytes {i}-{end}/{length}":
                raise ValueError("Incomplete range")
            if len(block.content)!=end-i+1:
                raise ValueError("Unexpected size for range")
            write_atomic(part,block.content)
            return part
        tmp=dest.with_suffix(".part")
        with ThreadPoolExecutor(6) as pool,tmp.open("wb") as stream:
            for p in pool.map(piece,range(0,length,block_size)):
                stream.write(p.read_bytes())
        os.replace(tmp,dest)
    assert dest.stat().st_size==length
    if digest:
        h=hashlib.sha256()
        with dest.open("rb") as s:
            for piece in iter(lambda:s.read(8<<20),b""):h.update(piece)
        if h.hexdigest()!=digest:
            raise ValueError("Unverified provider asset digest")
    return length


def safe():
    folder=BASE/"S1A_LOCAL.SAFE"
    folder.mkdir(parents=True,exist_ok=True)
    manifest=reply(AWS+"manifest.safe").content
    write_atomic(folder/"manifest.safe",manifest)
    doc=ET.fromstring(manifest)
    entries=sorted(set(x.attrib["href"].removeprefix("./") for x in doc.iter() if "href" in x.attrib))
    entries=[s for s in entries if not urlsplit(s).scheme and not s.startswith("/") and ".." not in Path(s).parts]
    def get(s):
        dest=folder/s
        dest.parent.mkdir(parents=True,exist_ok=True)
        alias=re.sub(r"s1a-iw-grd-(v[hv])-[0-9a-fTt-]+(?=\.)",r"iw-\1",s)
        if s.startswith("measurement/"):
            if "-vh-" in s:
                src=ROOT/"denmark_focused_control/private/measurement.tif"
                if src.is_file() and not dest.exists():os.link(src,dest)
            return ranged(AWS+alias,dest)
        if not dest.is_file():
            write_atomic(dest,reply(AWS+alias).content)
        return dest.stat().st_size
    with ThreadPoolExecutor(4) as pool:
        sizes=list(pool.map(get,entries))
    return dict(scene=SCENE,manifest_members=len(sizes),member_bytes_sum=sum(sizes))


def model():
    repo=BASE/"model"
    paths=["zoo/unet.py","conf_inf/r34.json","training/val_dataset.py","inference/tiling.py","inference/postprocessing.py",
           "predict_test_single.py","inference/run_inference.py","train_all.sh","folds.csv","train.sh"]
    tree=reply("https://api.github.com/repos/selimsef/xview3_solution/git/trees/"+COMMIT,params={"recursive":1}).json()
    sha={o["path"]:o["sha"] for o in tree["tree"]}
    for path in paths:
        data=reply(GIT+path).content
        if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=sha[path]:raise ValueError(path)
        file=repo/path
        file.parent.mkdir(parents=True,exist_ok=True)
        write_atomic(file,data)
    meta=reply("https://api.github.com/repos/selimsef/xview3_solution/releases/assets/53734688").json()
    assert meta["name"]==WEIGHT
    dest=BASE/WEIGHT
    n=ranged(meta["browser_download_url"],dest,meta["size"])
    return dict(commit=COMMIT,asset_id=meta["id"],name=WEIGHT,bytes=n,local_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=["safe","model","snap"])
    part=parser.parse_args().part
    if part=="model":result=model()
    elif part=="safe":result=safe()
    else:result=dict(bytes=ranged(SNAP,BASE/"snap-linux.sh",digest=SNAP_DIGEST),sha256=SNAP_DIGEST)
    (HERE/(part+"_source.json")).write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
