"""Bounded anonymous audit of temporal fields in the publicly served ShipSG release."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from struct import unpack_from
from zlib import crc32, decompress

from PIL import Image
import requests

FILE = "https://zenodo.org/api/records/15000157/files/ShipSG.zip/content"
PUBLIC = "https://zenodo.org/records/15000157/files/ShipSG.zip"
SIZE = 1_064_567_641


def span(first,last,url=FILE):
    for try_no in range(3):
        try:
            with requests.Session() as session:
                session.auth=lambda request:request
                h={"Range":f"bytes={first}-{last}","Accept-Encoding":"identity"}
                with session.get(url,headers=h,timeout=(7,14),stream=True,allow_redirects=False) as resp:
                    b=resp.raw.read(last-first+1)
                    if (resp.status_code==206 and len(b)==last-first+1 and
                        resp.headers.get("Content-Range")==f"bytes {first}-{last}/{SIZE}"):
                        return b,{"url":url,"http":206,"bytes":len(b),
                                  "content_range":resp.headers["Content-Range"],
                                  "sha256":sha256(b).hexdigest()}
                    if resp.status_code not in (429,500,502,503,504) or try_no==2:
                        raise ValueError(f"Unexpected public archive response {resp.status_code}")
        except requests.RequestException:
            if try_no==2:
                raise
    raise RuntimeError("No bounded HTTP 206")


def index_entries():
    tail,tail_meta=span(SIZE-65536,SIZE-1)
    end_record=tail.rfind(b"PK\x05\x06")
    assert end_record>=0
    _,disk,cd_disk,disk_items,items,length,offset,comment=unpack_from("<4s4H2LH",tail,end_record)
    assert not any((disk,cd_disk,comment)) and disk_items==items==3515 and length<300_000
    directory,dir_meta=span(offset,offset+length-1)
    dirs={}
    start=0
    for _ in range(items):
        r=unpack_from("<4s6H3L5H2L",directory,start)
        assert r[0]==b"PK\x01\x02"
        n,x,c=r[10:13]
        name=directory[start+46:start+46+n].decode("utf-8")
        dirs[name]={"method":r[4],"crc":r[7],"compressed":r[8],"uncompressed":r[9],"offset":r[16]}
        start+=46+n+x+c
    assert start==len(directory)
    return dirs,{"archive_bytes":SIZE,"items":items,"tail":tail_meta,"central_directory":dir_meta,
                 "extensions":dict(Counter(n.rsplit(".",1)[-1] for n in dirs if not n.endswith("/")))}


def decode_member(task):
    name,entry=task
    p=entry["offset"]
    local,header_meta=span(p,p+29)
    assert local[:4]==b"PK\x03\x04"
    n,x=unpack_from("<HH",local,26)
    assert n==len(name)
    head=p+30+n+x
    raw,body_meta=span(head,head+entry["compressed"]-1)
    data=decompress(raw,-15) if entry["method"]==8 else raw
    assert len(data)==entry["uncompressed"] and crc32(data)==entry["crc"]
    clocks=(306,36867,36868,36880,36881,36882)
    result={"member":name,"archive_local_header":header_meta,"archive_compressed_data":body_meta}
    if name.endswith(".json"):
        j=json.loads(data)
        captures=Counter("missing" if "date_captured" not in v else
                         "null" if v["date_captured"] is None else "set" for v in j["images"])
        result.update({"image_count":len(j["images"]),"annotations":len(j["annotations"]),
                       "images_with_reference_url":sum(bool(v.get("url")) for v in j["images"]),
                       "date_captured":dict(captures),"annotations_with_geo":
                       sum(bool(v.get("geo_info")) for v in j["annotations"]),
                       "image_schema_fields":sorted({k for v in j["images"] for k in v}),
                       "annotation_schema_fields":sorted({k for v in j["annotations"] for k in v})})
    elif name.endswith(".jpg"):
        with Image.open(BytesIO(data)) as im:
            im.load()
            ex=im.getexif()
            nested=ex.get_ifd(34665)
            result.update({"image_size":list(im.size),
                           "present_exif_clock_field_count":sum(k in ex or k in nested for k in clocks),
                           "has_gps_utc":any(k in ex.get_ifd(34853) for k in (7,29))})
    else:
        text=data.decode("utf-8")
        result["documentation_mentions_request_and_terms"]=all(k in text for k in
                                                                ("request","Terms and Conditions"))
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    dirs,meta=index_entries()
    a=[n for n in dirs if n.endswith("annotations_with_geo.json") or n.endswith("/README.md")]
    tr=[n for n in dirs if re.fullmatch(r"ShipSG/train/JPEGImages/img_[0-9]+\.jpg",n)]
    val=[n for n in dirs if re.fullmatch(r"ShipSG/val/JPEGImages/img_[0-9]+\.jpg",n)]
    assert len(tr)==2804 and len(val)==701
    a.extend((tr[0],tr[len(tr)//2],val[-1]))
    with ThreadPoolExecutor(4) as pool:
        one=pool.submit(span,0,1023)
        two=pool.submit(span,0,1023,PUBLIC)
        read=list(pool.map(decode_member,((n,dirs[n]) for n in a)))
        ap,api=one.result()
        wp,url=two.result()
    assert ap==wp and ap.startswith(b"PK\x03\x04")
    result={"author_archive":meta,"public_zip_prefix":[api,url],"aggregate_member_results":read,
            "ships_with_new_independent_absolute_clock":0,"new_independently_scoreable_km2":0}
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
