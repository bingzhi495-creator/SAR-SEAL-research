"""Bounded anonymous reads of public ZIP members with HTTP extent and CRC checks."""
from io import BytesIO
from pathlib import Path
import hashlib
import os
import struct
import zipfile
import zlib

import requests
from urllib3.util.retry import Retry


class Public(requests.Session):
    def __init__(self):
        super().__init__()
        self.auth=lambda request:request
        retry=Retry(total=3,backoff_factor=.7,status_forcelist=(429,500,502,503,504),allowed_methods={"GET"})
        self.mount("https://",requests.adapters.HTTPAdapter(max_retries=retry))

    def rebuild_auth(self,request,response):
        request.headers.pop("Authorization",None)


class Archive:
    def __init__(self,session,url,size):
        self.session=session
        self.url=url
        self.size=size
        self.bytes=0
        dest=os.environ.get("SAR_EXTERNAL_NONSHIP_CACHE")
        self.cache=Path(dest)/hashlib.sha256(url.encode()).hexdigest()[:16] if dest else None
        if self.cache:
            self.cache.mkdir(parents=True,exist_ok=True)
        end=self.fetch(size-65536,size)
        pos=end.rindex(b"PK\x05\x06")
        _,_,_,_,_,length,start,_=struct.unpack_from("<4s4H2IH",end,pos)
        if start==0xffffffff or length==0xffffffff:
            signature,_,pointer,disks=struct.unpack_from("<4sIQI",end,pos-20)
            assert signature==b"PK\x06\x07" and disks==1
            at=pointer-(size-len(end))
            signature,_,_,_,_,_,_,_,length,start=struct.unpack_from("<4sQHHIIQQQQ",end,at)
            assert signature==b"PK\x06\x06"
        directory=self.fetch(start,size)
        self.members={m.filename:m for m in zipfile.ZipFile(BytesIO(directory)).infolist()}
        # ZipFile on the isolated central directory subtracts the original start.
        self.start=start
        ordered=sorted(self.members.values(),key=lambda x:x.header_offset)
        self.member_end={m.filename:(start+ordered[i+1].header_offset if i+1<len(ordered) else start)
                         for i,m in enumerate(ordered)}

    def fetch(self,start,end,limit=16*1024**2):
        if not 0<end-start<=limit:
            raise ValueError("Requested range exceeds audit bound")
        dest=self.cache/f"{start}_{end}.bin" if self.cache else None
        if dest and dest.is_file():
            b=dest.read_bytes()
            if len(b)!=end-start:raise OSError("Truncated ordinary cache")
            self.bytes+=len(b)
            return b
        with self.session.get(self.url,headers={"Range":f"bytes={start}-{end-1}","Accept-Encoding":"identity"},
                              timeout=(12,45),stream=True) as r:
            if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{self.size}":
                raise OSError(f"Range not confirmed, status={r.status_code}")
            b=r.raw.read(end-start)
        if len(b)!=end-start:
            raise OSError("Truncated response")
        if dest:
            dest.write_bytes(b)
        self.bytes+=len(b)
        return b

    def member(self,key,limit=16*1024**2):
        m=self.members[key]
        pos=self.start+m.header_offset
        payload=self.fetch(pos,self.member_end[key],limit)
        if payload[:4]!=b"PK\x03\x04":
            raise ValueError("Bad local header")
        names,extra=struct.unpack_from("<HH",payload,26)
        start=30+names+extra
        buf=payload[start:start+m.compress_size]
        return self.decode(m,buf)

    @staticmethod
    def decode(m,buf):
        if m.compress_type==8:
            buf=zlib.decompress(buf,-15)
        elif m.compress_type!=0:
            raise ValueError("Unsupported compression")
        if len(buf)!=m.file_size or zlib.crc32(buf)!=m.CRC:
            raise OSError("Unverified ZIP member")
        return buf

    def directory(self,prefix):
        """Read a contiguous, named directory only, without fetching adjacent tables."""
        members=sorted(self.members.values(),key=lambda z:z.header_offset)
        selected=[i for i,z in enumerate(members) if z.filename.startswith(prefix+"/")]
        if not selected or selected!=list(range(selected[0],selected[-1]+1)):
            raise ValueError("Directory is not contiguous")
        offset=members[selected[0]].header_offset
        end=members[selected[-1]+1].header_offset if selected[-1]+1<len(members) else 0
        data=self.fetch(self.start+offset,self.start+end)
        rows={}
        for i in selected:
            m=members[i]
            if m.is_dir():continue
            p=m.header_offset-offset
            if data[p:p+4]!=b"PK\x03\x04":
                raise ValueError("Bad local header")
            name,extra=struct.unpack_from("<HH",data,p+26)
            lo=p+30+name+extra
            rows[m.filename.rsplit("/",1)[1]]=self.decode(m,data[lo:lo+m.compress_size])
        return rows
