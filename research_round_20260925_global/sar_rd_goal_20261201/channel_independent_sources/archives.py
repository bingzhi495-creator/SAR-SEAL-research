"""Read public archive directories and selected short members without opening unrelated files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import sys
import zipfile
import zlib

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY))
from acquire_positive import PublicSession,write_atomic
ZEN="https://zenodo.org/api/records/"


def fetch(url,first=None,last=None):
    range_value=f"bytes={first}-{last}" if first is not None else (f"bytes=-{last}" if last else None)
    headers={"Range":range_value,"Accept-Encoding":"identity"} if range_value else {}
    params={"scientific_archive_range":range_value.split("=")[1]} if range_value else {}
    with PublicSession() as session:
        for n in range(4):
            try:
                r=session.get(url,timeout=(8,60),headers=headers,params=params)
                r.raise_for_status()
                if range_value:
                    assert r.status_code==206
                    a,b,total=map(int,re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers["Content-Range"]).groups())
                    assert (a,b)==((first,last) if first is not None else (total-last,total-1))
                    assert b-a+1==len(r.content)
                return r.content
            except OSError:
                if n==3:raise


def cached(url,p):
    if not p.exists():write_atomic(p,fetch(url))
    return p.read_bytes()


def zen_record(cache,i):
    return json.loads(cached(ZEN+str(i),cache/f"record_{i}.json"))


class Directory:
    def __init__(self,cache,record,key):
        file,=[f for f in record["files"] if f["key"]==key]
        self.cache=cache
        self.url=file["links"]["self"]
        self.stem=key.replace(".zip","")
        path=cache/(self.stem+".central")
        size=file["size"]
        tail=fetch(self.url,last=22)
        sig,d0,d1,n,total,cd_len,start,note=struct.unpack("<4s4H2IH",tail)
        assert sig==b"PK\x05\x06" and d0==d1==note==0 and n==total and start+cd_len+22==size
        if not path.exists():write_atomic(path,fetch(self.url,start,start+cd_len-1))
        data=path.read_bytes()
        assert len(data)==cd_len
        eocd=struct.pack("<4s4H2IH",sig,0,0,n,n,cd_len,0,0)
        with zipfile.ZipFile(BytesIO(data+eocd)) as z:
            self.files=[f for f in z.infolist() if not f.is_dir() and not f.filename.startswith("__MACOSX/")]

    def member(self,info):
        key=sha256(info.filename.encode()).hexdigest()[:24]
        out=self.cache/(self.stem+"_"+key+".member")
        if not out.exists():
            start=info.header_offset
            h=fetch(self.url,start,start+29)
            assert h[:4]==b"PK\x03\x04"
            fn,extra=struct.unpack_from("<HH",h,26)
            a=start+30+fn+extra
            compressed=fetch(self.url,a,a+info.compress_size-1)
            assert info.compress_type in (0,8)
            body=zlib.decompress(compressed,-15) if info.compress_type else compressed
            assert len(body)==info.file_size and zlib.crc32(body)==info.CRC
            write_atomic(out,body)
        return out.read_bytes()
