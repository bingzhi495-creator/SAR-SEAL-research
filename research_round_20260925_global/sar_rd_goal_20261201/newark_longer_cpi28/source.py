"""Fetch only the two real outer wings of the previously verified central CPHD window."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

import numpy as np
import requests

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]
PUB=HERE.parent
OLD=D/"newark_jan28_search"
CACHE=D/HERE.name
sys.path.insert(0,str(PUB/"phase_history_rd"))
import sample
READ=lambda p:json.loads(p.read_bytes())
LENGTHS=(64,128,256)
START=34881


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")


class Original:
    def __init__(self):
        self.folder=OLD/"cphd_ranges"
        self.info=READ(self.folder/"object.json")
        self.size=self.info["size"]
        self.channels=[]
        for file in self.folder.glob("*.bin"):
            i,n=map(int,file.stem.split("_"))
            self.channels.append((i,n,file))

    def part(self,start,amount):
        for pos,n,file in self.channels:
            if pos<=start and start+amount<=pos+n:
                with file.open("rb") as f:
                    f.seek(start-pos);b=f.read(amount)
                assert len(b)==amount
                return b
        raise ValueError("Range outside registered ordinary cache")


def parameters():
    src=Original()
    meta=sample.metadata(src)
    ch,p=sample.pvp_array(src,meta,START-96,256)
    assert len(p["TxTime"])==256 and np.all(np.diff(p["TxTime"])>0)
    assert all(np.isfinite(v).all() for v in p.values())
    assert np.all(p["FX2"]>p["FX1"]) and np.all(p["SCSS"]>0)
    if "SIGNAL" in p:assert (p["SIGNAL"]==1).all()
    assert meta[4]=="CF8" and meta[1].findtext("Global/DomainType")=="FX"
    width=int(ch.findtext("NumSamples")); stride=width*8
    offset=meta[2]["SIGNAL"][0]+int(ch.findtext("SignalArrayByteOffset"))
    assert (START+160)*stride+int(ch.findtext("SignalArrayByteOffset"))<=meta[2]["SIGNAL"][1]
    return src,meta,ch,p,width,stride,offset


def fetch():
    CACHE.mkdir(exist_ok=True,parents=True)
    src,meta,ch,p,width,stride,offset=parameters()
    full=src.info["url"];etag=src.info["etag"]
    assert urlparse(full).hostname=="umbra-open-data-catalog.s3.us-west-2.amazonaws.com"
    assert READ(PUB/"newark_jan28_reference/radar.json")["CPHD"]==full
    starts=list(range(START-96,START,16))+list(range(START+64,START+160,16))
    total=192*stride
    assert total<=110*1024**2
    def chunk(index):
        start=offset+index*stride
        n=16*stride
        end=start+n-1
        file=CACHE/f"vectors_{index}_16.bin"
        proof=file.with_suffix(".json")
        if file.exists() and proof.exists():
            rec=READ(proof)
            assert rec["etag"]==etag and sha256(file.read_bytes()).hexdigest()==rec["sha256"] and file.stat().st_size==n
            return n
        remote=requests.get(full,params={"r":f"{start}-{end}"},headers={"Range":f"bytes={start}-{end}","If-Match":etag,
             "Accept-Encoding":"identity"},auth=lambda r:r,timeout=(15,75),stream=True)
        with remote:
            remote.raise_for_status()
            assert remote.status_code==206 and remote.headers["Content-Range"]==f"bytes {start}-{end}/{src.size}"
            assert remote.headers["ETag"]==etag
            raw=remote.raw.read(n+1)
            assert len(raw)==n
        temp=file.with_suffix(".part");temp.write_bytes(raw);temp.replace(file)
        save(proof,dict(start=start,bytes=n,etag=etag,sha256=sha256(raw).hexdigest()))
        return len(raw)
    with ThreadPoolExecutor(max_workers=4) as threads:
        verified=sum(threads.map(chunk,starts))
    assert verified==total
    save(HERE/"source.json",dict(source=full,etag=etag,source_object_bytes=src.size,wings_bytes=total,
         reused_center_signal_bytes=64*stride,reused_pvp=True,each_range_checked=True,unique_extra_pulses=192,
         original_fast_frequency_bins=width,midpoint_vector_index=START+31.5,
         centers={str(n):[START+(64-n)//2,START+(64+n)//2-1] for n in LENGTHS}))


def signals():
    src,meta,ch,p,width,stride,offset=parameters()
    chunks=[]
    for index in range(START-96,START+160,16):
        if START<=index<START+64:
            raw=src.part(offset+index*stride,16*stride)
        else:
            file=CACHE/f"vectors_{index}_16.bin";raw=file.read_bytes()
            assert sha256(raw).hexdigest()==READ(file.with_suffix(".json"))["sha256"]
        iq=np.frombuffer(raw,dtype=">f4").reshape(16,width,2)
        z=iq[:,:,0].astype("f8")+1j*iq[:,:,1].astype("f8")
        chunks.append(z)
    out=np.concatenate(chunks)*p.get("AmpSF",np.ones(256))[:,None]
    assert out.shape==(256,width) and np.isfinite(out).all() and out.real.any() and out.imag.any()
    return out,p,meta


if __name__=="__main__":
    fetch()

