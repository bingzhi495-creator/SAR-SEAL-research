"""Recover image-only IDs from the published split and PNG image bytes.
No test labels. The detector itself reads JPG. Output stays private.
"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import cv2
import argparse
import numpy as np
import json

def check(condition):
    if not condition:
        raise ValueError("Unexpected split, image or manifest checksum")

def build(a):
    files=sorted(s.split()[0] for s in a.split.read_text(encoding="utf-8-sig").splitlines() if s.strip())
    check(len(set(files))==len(files)==1962)
    check(sha256("\n".join(files).encode()).hexdigest()=="6196c0253d195845f80773c5bfc6bb77ad888bb1553cd5df39d8012c167a13ed")
    records=[]
    cv2.setNumThreads(1)
    with ZipFile(a.png) as db:
        for i,f in enumerate(files):
            name=Path(f).stem+".png"
            member="images/"+name
            entry=db.getinfo(member)
            raw=db.read(entry)
            rgb=cv2.imdecode(np.frombuffer(raw,"u1"),cv2.IMREAD_COLOR)[:,:,::-1]
            check(rgb.shape==(800,800,3))
            records.append(dict(bytes=len(raw),crc32="%08x"%entry.CRC,decoded_rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
                encoded_sha256=sha256(raw).hexdigest(),file_name=name,height=800,image_id=i,member=member,
                source_prefix=name.split("_")[0],width=800))
            if (i+1)%500==0:print(i+1,flush=True)
    payload=(json.dumps(records,sort_keys=True,separators=(",",":"))+"\n").encode()
    h=sha256(payload).hexdigest()
    check(h=="dd42cbf5ef415dc152bab9160c5eb385ea33255d697fba2dddf49917eda3ee1b")
    with a.out.open('xb') as f:f.write(payload)
    print(h,len(records))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("split","png","out"):p.add_argument("--"+k,type=Path,required=True)
    build(p.parse_args())
