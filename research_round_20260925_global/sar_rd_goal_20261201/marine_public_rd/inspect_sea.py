"""Inspect independently identifiable sea-surface observations in the authors' public PD archive."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO, RawIOBase
import json
from pathlib import Path
import re
import struct
import sys
import zipfile
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from acquire_positive import PublicSession

PRODUCT = "14LxUv0K3gSVwmgRe6IyY4YZ8g_4Kzc-x"
ENDPOINT = "https://drive.usercontent.google.com/download"
SIZE = 5033459295


class Archive(RawIOBase):
    def __init__(self):
        self.offset = 0
        self.transferred = 0

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self,offset,whence=0):
        origin = (0,self.offset,SIZE)[whence]
        self.offset = origin + offset
        if self.offset < 0:
            raise OSError("Invalid archive offset")
        return self.offset

    def read(self,n=-1):
        start = self.offset
        end = SIZE-1 if n<0 else min(SIZE-1,start+n-1)
        if end<start:
            return b""
        if end-start+1>24*1024*1024:
            raise ValueError("Unexpectedly large metadata or frame read")
        cache = HERE/"private"/f"directory_{start}_{end}.bin"
        if end-start >= 1024*1024:
            if cache.is_file() and cache.stat().st_size == end-start+1:
                b = cache.read_bytes()
            else:
                block=1024*1024
                chunks=[(x,min(end,x+block-1)) for x in range(start,end+1,block)]
                with ThreadPoolExecutor(4) as pool:
                    b=b"".join(pool.map(lambda bounds:self.fetch(*bounds),chunks))
                cache.parent.mkdir(exist_ok=True)
                cache.with_suffix(".tmp").write_bytes(b)
                cache.with_suffix(".tmp").replace(cache)
        else:
            b=self.fetch(start,end)
        self.offset += len(b)
        self.transferred += len(b)
        return b

    def fetch(self,start,end):
        query = {"id":PRODUCT,"export":"download","confirm":"t","range_block":f"{start}-{end}"}
        for attempt in range(3):
            try:
                with PublicSession() as session, session.get(ENDPOINT,params=query,headers={"Range":f"bytes={start}-{end}",
                      "Accept-Encoding":"identity"},timeout=(8,25),stream=True) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                        raise ValueError("Unexpected public archive range response")
                    b=response.raw.read(end-start+2)
                if len(b)!=end-start+1:
                    raise IOError("Incomplete public range")
                return b
            except OSError:
                if attempt==2:
                    raise

def index(archive):
    out = Counter()
    for name in archive.namelist():
        if "/range_doppler_numpy/" in name and name.endswith(".npy") and not name.startswith("__MACOSX/"):
            out[name.rsplit("/range_doppler_numpy/",1)[0]] += 1
    return out


def array_from_member(args):
    remote,info,next_offset=args
    if next_offset-info.header_offset > 2*1024*1024:
        raise ValueError("Expected a single small sea frame")
    cache=HERE/"private"/(hashlib.sha256(info.filename.encode()).hexdigest()+".member")
    cache.parent.mkdir(exist_ok=True)
    raw=cache.read_bytes() if cache.is_file() else remote.fetch(info.header_offset,next_offset-1)
    header=struct.unpack_from("<4s5H3I2H",raw,0)
    nname,nextra=header[-2:]
    if header[0]!=b"PK\x03\x04" or raw[30:30+nname].decode("utf8")!=info.filename:
        raise ValueError("Local ZIP file name does not match central directory")
    start=30+nname+nextra
    body=raw[start:start+info.compress_size]
    if info.compress_type==zipfile.ZIP_DEFLATED:
        body=zlib.decompress(body,-15)
    elif info.compress_type!=zipfile.ZIP_STORED:
        raise ValueError("Unsupported ZIP encoding")
    if len(body)!=info.file_size or zlib.crc32(body)!=info.CRC:
        raise ValueError("Public ZIP member failed integrity check")
    if not cache.is_file():
        cache.write_bytes(raw)
    a=np.load(BytesIO(body),allow_pickle=False)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite values in measured sea file")
    return a


def audit():
    with Archive() as remote,zipfile.ZipFile(remote) as pack:
        sequences={k:v for k,v in index(pack).items() if k.endswith("_SeaBoat")}
        if sorted(sequences.values())!=[92,111]:
            raise ValueError("Sea-surface boat sequence roster changed")
        members={v.filename:v for v in pack.infolist()}
        infos=sorted(members.values(),key=lambda v:v.header_offset)
        ends={a.filename:b.header_offset for a,b in zip(infos,infos[1:])}
        ends[infos[-1].filename]=pack.start_dir
        output=[]
        for seq,total in sorted(sequences.items()):
            root=seq+"/range_doppler_numpy/"
            frame_ids=sorted((n[len(root):-4] for n in members if n.startswith(root) and n.endswith(".npy")),
                             key=lambda s:tuple(int(v) if v.isdigit() else v for v in re.split("(\\d+)",s)))
            def keys(fid):
                return [root+fid+".npy",*(seq+"/annotations/"+kind+"/"+fid+"/range_doppler.npy"
                        for kind in ("sparse","dense"))]
            coverage=sum(all(k in members for k in keys(fid)) for fid in frame_ids)
            crcs=[members[keys(fid)[0]].CRC for fid in frame_ids]
            chosen=[frame_ids[i] for i in (0,len(frame_ids)//2,len(frame_ids)-1)]
            cases=[]
            for fid in chosen:
                paths=keys(fid)
                with ThreadPoolExecutor(3) as pool:
                    a,s,d=pool.map(array_from_member,[(remote,members[k],ends[k]) for k in paths])
                obs=dict(rd_shape=list(a.shape),rd_dtype=str(a.dtype),rd_nonzero=int(np.count_nonzero(a)),
                         rd_min=float(np.min(a)),rd_max=float(np.max(a)))
                for kind,lab in (("sparse",s),("dense",d)):
                    if lab.shape[1:]!=a.shape or not np.all((lab==0)|(lab==1)) or not np.all(lab.sum(axis=0)==1):
                        raise ValueError("Expected an exhaustive five-channel one-hot array")
                    counts=lab.sum(axis=(1,2)).astype(int)
                    major=int(np.argmax(counts))
                    obs[kind]=dict(shape=list(lab.shape),dtype=str(lab.dtype),
                                   per_channel_pixels=counts.tolist(),majority_channel_index=major)
                if obs["sparse"]["majority_channel_index"]!=obs["dense"]["majority_channel_index"]:
                    raise ValueError("Inconsistent background channel")
                channels=np.arange(len(s))!=major
                obs["sparse_foreground_outside_dense_foreground"]=int(np.count_nonzero((s[channels]!=0)&(d[channels]==0)))
                cases.append(obs)
            output.append(dict(source_sequence=seq.split("/")[-1],frames=total,with_both_annotation_files=coverage,
                               distinct_spectrum_file_crc32=len(set(crcs)),
                               selected_order=["first","middle","last"],cases=cases))
    report=dict(dataset="KuRALS-PD maritime boat sequences",source_archive_bytes=SIZE,
                archive_public_id=PRODUCT,historical_sequences=output,independent_event_accuracy=None,
                paired_sar_frames_found_in_examined_products=0)
    (HERE/"measurements.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--directory-only",action="store_true")
    if p.parse_args().directory_only:
        with Archive() as remote,zipfile.ZipFile(remote) as pack:
            print("sea-frame counts",{k:v for k,v in index(pack).items() if k.endswith("_SeaBoat")})
    else:
        audit()
