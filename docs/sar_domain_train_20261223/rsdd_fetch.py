"""Get only the needed public RSDD-SAR image archive members, with CRC and size checks.

Use the Instance-RSDD instance polygons independently. The mirror's box labels are not used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import hashlib, json, re, struct, threading, time, zlib
import requests

FILE_ID = "1PJxr7Tbr_ZAzuG8MNloDa4mLaRYCD3qc"
BASE = "https://drive.usercontent.google.com/download"
SIZE = 1334274952
CD_START = 1333234226
CD_HASH = "0d270fdb35120a341dff3940790d13173d603ee05b99ec9dd57efa1f82521d9e"
TRAIN_HASH = "54c92363aafe07dca084382a258190d436005d8df839f5de13995c89bd662b92"
THREAD = threading.local()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def download_info():
    resp = requests.get(BASE, params={"id":FILE_ID, "export":"download"}, timeout=(10,30))
    resp.raise_for_status()
    form = dict(re.findall(r'type="hidden" name="([^"]+)" value="([^"]*)"',resp.text))
    assert "rsdd.zip" in resp.text and form["id"]==FILE_ID and form["confirm"]=="t"
    return form


def get(form, lo, hi):
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    with THREAD.session.get(BASE, params=form, headers={"Range":f"bytes={lo}-{hi-1}"},
                            timeout=(12,60), stream=True) as resp:
        if resp.status_code!=206 or resp.headers.get("Content-Range")!=f"bytes {lo}-{hi-1}/{SIZE}":
            raise IOError("Unexpected HTTP range response " + str(resp.status_code))
        data=resp.content
        if len(data)!=hi-lo:
            raise IOError("Short range response")
        return data


def members(directory):
    assert digest(directory)==CD_HASH
    trailer=struct.pack("<4s4H2LH",b"PK\x05\x06",0,0,14015,14015,len(directory),0,0)
    with ZipFile(BytesIO(directory+trailer)) as archive:
        files=sorted(archive.infolist(),key=lambda m:m.header_offset)
    records={}
    for n,m in enumerate(files):
        if m.filename.startswith("rsdd/JPEGImages/") and m.filename.endswith(".jpg"):
            end=files[n+1].header_offset if n+1<len(files) else CD_START
            assert 0<m.header_offset<end<=CD_START and end-m.header_offset<2**20
            assert m.compress_type in (ZIP_STORED,ZIP_DEFLATED)
            records[Path(m.filename).name]=(m,end)
    assert len(records)==7000
    return records


def decode(member,blob):
    layout=struct.Struct("<4s5H3I2H")
    sig,_,flags,method,_,_,_,_,_,nl,el=layout.unpack_from(blob)
    assert sig==b"PK\x03\x04" and not flags & 1 and method==member.compress_type
    assert blob[layout.size:layout.size+nl]==member.filename.encode("ascii")
    offset=layout.size+nl+el
    compressed=blob[offset:offset+member.compress_size]
    assert len(compressed)==member.compress_size
    data=zlib.decompress(compressed,-15) if method==ZIP_DEFLATED else compressed
    assert len(data)==member.file_size and zlib.crc32(data)==member.CRC
    return data


def subset(annotations,dev):
    raw=annotations.read_bytes()
    assert digest(raw)==TRAIN_HASH
    train={row["file_name"] for row in json.loads(raw)["images"]}
    excluded={row["file_name"] for row in json.loads(dev.read_bytes())}
    assert len(train)==2810 and len(excluded)==74 and excluded<=train
    return train-excluded


def fetch(form,lo,hi,records,folder):
    for attempt in range(5):
        try:
            blob=get(form,lo,hi)
            break
        except (requests.RequestException,IOError) as e:
            if attempt==4:
                raise RuntimeError(f"Range failed after retries at {lo}, {type(e).__name__}") from None
            time.sleep(2**attempt)
    for member,end in records:
        data=decode(member,blob[member.header_offset-lo:end-lo])
        dest=folder/Path(member.filename).name
        with dest.open("xb") as out:
            out.write(data)
    return len(records),len(blob)


def main(a):
    assert __debug__
    directory=a.directory.read_bytes() if a.directory else get(download_info(),CD_START,SIZE-22)
    catalog=members(directory)
    names=subset(a.annotations,a.dev)
    a.images.mkdir(exist_ok=True,parents=True)
    remain=[]
    for name in names:
        p=a.images/name
        member,end=catalog[name]
        if p.exists():
            data=p.read_bytes()
            assert len(data)==member.file_size and zlib.crc32(data)==member.CRC
        else:
            remain.append((member,end))
    batches=[]
    for m,end in sorted(remain,key=lambda t:t[0].header_offset):
        if batches and end-batches[-1][0]<4*2**20 and m.header_offset-batches[-1][1]<=220000:
            batches[-1][1]=end
            batches[-1][2].append((m,end))
        else:
            batches.append([m.header_offset,end,[(m,end)]])
    n=len(names)-len(remain)
    print("needed",len(remain),"ranges",len(batches),"bytes",sum(h-l for l,h,_ in batches),flush=True)
    if not batches:return
    form=download_info()
    total=0
    start=time.perf_counter()
    with ThreadPoolExecutor(a.jobs) as pool:
        work=[pool.submit(fetch,form,*batch,a.images) for batch in batches]
        for i,future in enumerate(as_completed(work),1):
            count,received=future.result()
            n+=count
            total+=received
            if i%20==0 or i==len(work):
                print(i,n,total,round(time.perf_counter()-start,1),flush=True)
    assert n==len(names)==2736


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("directory","dev","annotations","images"):
        cli.add_argument("--"+key,type=Path,required=key!="directory")
    cli.add_argument("--jobs",type=int,default=6)
    main(cli.parse_args())
