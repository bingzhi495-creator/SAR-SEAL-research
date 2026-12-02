"""Read only the two historical daily members and the directory of the Finnish author archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile
import zlib
import requests

RECORD="https://zenodo.org/api/records/8112336"
FILE="https://zenodo.org/records/8112336/files/AIS_Dataset.zip"
DAY="2021-09-22"


def read_range(start, end, total, directory):
    path=directory/f"range_{start}_{end}.bin"
    if path.exists():
        data=path.read_bytes()
        assert len(data)==end-start+1
        return data
    failure=None
    for attempt in range(4):
        try:
            with requests.Session() as s:
                s.auth=lambda r:r
                with s.get(FILE,params={"download":1,"start":start},stream=True,timeout=(20,75),
                        headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}) as out:
                    assert out.status_code==206 and out.headers["Content-Range"]==f"bytes {start}-{end}/{total}"
                    data=out.content
            assert len(data)==end-start+1
            temp=path.with_suffix(".partial")
            temp.write_bytes(data)
            temp.replace(path)
            return data
        except (AssertionError,requests.RequestException) as err:
            failure=err
            time.sleep(1+attempt)
    raise RuntimeError(f"Official range unavailable at {start}-{end}") from failure


class ArchiveDirectory(io.RawIOBase):
    def __init__(self,tail,total):
        self.tail=tail
        self.start=total-len(tail)
        self.size=total
        self.offset=0

    def seek(self, value, whence=0):
        self.offset=(0,self.offset,self.size)[whence]+value
        return self.offset

    def tell(self):
        return self.offset

    def read(self,n=-1):
        assert self.offset>=self.start
        a=self.offset-self.start
        data=self.tail[a:] if n<0 else self.tail[a:a+n]
        self.offset+=len(data)
        return data


def acquire(cache):
    cache.mkdir(parents=True,exist_ok=True)
    meta=cache/"record.bin"
    if not meta.exists():
        r=requests.get(RECORD,timeout=40,auth=lambda req:req);r.raise_for_status();meta.write_bytes(r.content)
    record=json.loads(meta.read_bytes())
    f,=record["files"]
    total=f["size"]
    assert f["key"]=="AIS_Dataset.zip" and record["metadata"]["license"]["id"]=="cc-by-4.0"
    tail=cache/"end.bin"
    size=170000
    if not tail.exists():
        tail.write_bytes(read_range(total-size,total-1,total,cache))
    z=ZipFile(ArchiveDirectory(tail.read_bytes(),total))
    rows={}
    for kind in ("metadata","location"):
        entry,=[t for t in z.infolist() if t.filename.endswith("/"+DAY+"-"+kind+".csv")]
        begin=entry.header_offset
        header=read_range(begin,begin+29,total,cache)
        assert header[:4]==b"PK\x03\x04" and entry.compress_type==8
        name_n,extra_n=struct.unpack("<HH",header[26:30])
        start=begin+30+name_n+extra_n
        name=read_range(begin+30,start-1,total,cache)[:name_n].decode()
        assert name==entry.filename
        output=cache/(DAY+"-"+kind+".deflate")
        if not output.exists():
            stop=start+entry.compress_size
            slices=[(a,min(a+2*1024**2,stop)-1) for a in range(start,stop,2*1024**2)]
            with ThreadPoolExecutor(4) as pool:
                payload=b"".join(pool.map(lambda pair:read_range(*pair,total,cache),slices))
            raw=zlib.decompress(payload,-15)
            assert len(raw)==entry.file_size and zlib.crc32(raw)==entry.CRC
            temp=output.with_suffix(".partial")
            temp.write_bytes(payload)
            temp.replace(output)
        else:
            raw=zlib.decompress(output.read_bytes(),-15)
            assert len(raw)==entry.file_size and zlib.crc32(raw)==entry.CRC
        rows[kind]={"compressed_bytes":entry.compress_size,"uncompressed_bytes":entry.file_size,"crc32_verified":True}
    return dict(archive_bytes=total,archive_members=len(z.infolist()),license="CC-BY-4.0",selected_members=rows)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cache",type=Path)
    print(json.dumps(acquire(a.parse_args().cache)))

