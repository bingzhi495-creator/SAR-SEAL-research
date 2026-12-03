"""Replay the public LS-SSDD whole-scene GRDH/Mission RAW identity and access checks."""
import io
import json
import re
import struct
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests
from pypdf import PdfReader
from shapely.geometry import Polygon
from shapely.validation import make_valid

DRIVE = "https://drive.usercontent.google.com/download"
ARCHIVE_ID = "1-fSKYsKr5wuYuXJE2CDX_Yfr4Ylwjfqm"
ARCHIVE_BYTES = 8_330_179_676
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
MANUAL = "LS-SSDD-v1.0-OPEN/Tools/user_manual.pdf"


class PublicSession(requests.Session):
    def __init__(self):
        super().__init__()
        self.auth=lambda req:req

    def rebuild_auth(self, req, response):
        req.headers.pop("Authorization",None)


def bounded(url, cap, *, params=None, span=None, redirects=True):
    headers={"Accept-Encoding":"identity"}
    if span:
        headers["Range"]=f"bytes={span[0]}-{span[1]}"
    with PublicSession() as session, session.get(url,params=params,headers=headers,
            allow_redirects=redirects,stream=True,timeout=(6,23)) as response:
        data=response.raw.read(cap+1)
        if len(data)>cap:
            raise ValueError("Response crossed its byte limit")
        return data,{"status":response.status_code,"bytes":len(data),
                     "content_range":response.headers.get("Content-Range"),
                     "location_host":urlsplit(response.headers.get("Location","")).hostname}


def archive_range(lo,hi):
    data,access=bounded(DRIVE,hi-lo+1,params={"id":ARCHIVE_ID,"export":"download",
        "confirm":"t","slice":f"{lo}-{hi}"},span=(lo,hi))
    if access["status"]!=206 or access["content_range"]!=f"bytes {lo}-{hi}/{ARCHIVE_BYTES}" or len(data)!=hi-lo+1:
        raise ValueError("Author ZIP range could not be verified")
    return data


def author_member(info, central_offset):
    offset=central_offset+info.header_offset
    if info.compress_size>350_000 or info.file_size>500_000 or info.compress_type!=zipfile.ZIP_DEFLATED:
        raise ValueError("Unexpected author document encoding or size")
    body=archive_range(offset,offset+info.compress_size+160)
    signature,*_,name_size,extra_size=struct.unpack_from("<4s5H3L2H",body)
    header=30+name_size+extra_size
    if signature!=b"PK\x03\x04" or body[30:30+name_size].decode()!=info.filename:
        raise ValueError("Invalid local archive member header")
    decoded=zlib.decompress(body[header:header+info.compress_size],-15)
    if len(decoded)!=info.file_size or zlib.crc32(decoded)&0xffffffff!=info.CRC:
        raise ValueError("Archive member integrity check failed")
    return decoded


def label_counts(task):
    info, central_offset=task
    tree=ElementTree.fromstring(author_member(info,central_offset))
    dim=[int(tree.findtext("size/"+axis)) for axis in ("width","height")]
    labels=tree.findall("object")
    if dim!=[24_000,16_000] or any(l.findtext("name").strip().lower()!="ship" for l in labels):
        raise ValueError("Unexpected whole-scene XML dimensions or labels")
    for label in labels:
        x1,y1,x2,y2=[int(label.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
        if not (1<=x1<=x2<=dim[0] and 1<=y1<=y2<=dim[1]):
            raise ValueError("Whole-scene box outside the released pixel array")
    return Path(info.filename).stem,{"shape_wh":dim,"ship_boxes":len(labels),"xml_bytes":info.file_size,
                                     "local_zip_integrity_check":"CRC-32 and length verified"}


def split_counts(train_info, test_info, central_offset):
    train=author_member(train_info,central_offset).decode().split()
    test=author_member(test_info,central_offset).decode().split()
    train_scenes=sorted({int(n.split("_")[0]) for n in train})
    test_scenes=sorted({int(n.split("_")[0]) for n in test})
    if (len(set(train))!=len(train) or len(set(test))!=len(test) or set(train)&set(test)
            or train_scenes!=list(range(1,11)) or test_scenes!=list(range(11,16))):
        raise ValueError("Unexpected training/test overlap or product split")
    return {"train_chips":len(train),"test_chips":len(test),
            "train_source_scenes":train_scenes,"test_source_scenes":test_scenes,
            "shared_chips":0,"local_zip_integrity_check":"CRC-32 and length verified"}


def manual():
    tail_start=ARCHIVE_BYTES-80_000
    tail=archive_range(tail_start,ARCHIVE_BYTES-1)
    marker=tail.rfind(b"PK\x06\x06")
    _,_,_,_,_,_,_,_,central_size,central_offset=struct.unpack_from("<4sQ2H2L4Q",tail,marker)
    if not 0<central_size<3_000_000 or ARCHIVE_BYTES-central_offset>3_001_024:
        raise ValueError("Unexpected ZIP directory size")
    central=archive_range(central_offset,ARCHIVE_BYTES-1)
    with zipfile.ZipFile(io.BytesIO(central)) as archive:
        slots=archive.namelist()
        member=archive.getinfo(MANUAL)
        labels=[archive.getinfo(f"LS-SSDD-v1.0-OPEN/Annotations/{index:02}.xml") for index in range(11,16)]
        train_info,test_info=[archive.getinfo(f"LS-SSDD-v1.0-OPEN/ImageSets/Main/{name}.txt")
                              for name in ("train","test")]
    pdf=author_member(member,central_offset)
    page=PdfReader(io.BytesIO(pdf)).pages[1].extract_text()
    ids=re.findall(r"(\d{2})\.jpg\s+(S1[AB]_IW_GRDH_1SDV_\S+)",page)
    if [int(i) for i,_ in ids]!=list(range(1,16)):
        raise ValueError("Author scene table is incomplete")
    with ThreadPoolExecutor(5) as pool:
        count=dict(pool.map(label_counts,[(current,central_offset) for current in labels]))
    return ids,{"archive_bytes":ARCHIVE_BYTES,"archive_source_id":ARCHIVE_ID,
                "parsed_members":len(slots),"directory_read_bytes":len(central),
                "manual_compressed_bytes":member.compress_size,"manual_utf8_extraction_page":2,
                "manual_integrity_check":"ZIP member size and CRC-32 agree",
                "whole_scene_annotation_entries":sum(bool(re.search(r"/Annotations/\d{2}\.xml$",n)) for n in slots),
                "original_test_annotation_aggregate":count,
                "original_split":split_counts(train_info,test_info,central_offset)}


def utc(text):
    return datetime.strptime(text,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def iso(instant):
    return instant.isoformat().replace("+00:00","Z")


def cmr(params):
    b,info=bounded(CMR,160_000,params=dict(params,provider="ASF",page_size=40))
    if info["status"]!=200:
        raise ValueError("CMR request failed")
    return json.loads(b)["feed"]["entry"],info


def geo(item):
    p=[float(x) for x in item["polygons"][0][0].split()]
    return make_valid(Polygon(list(zip(p[1::2],p[::2]))))


def identity(item):
    index, L1=item
    l1=L1.split("_")
    start,end=map(utc,l1[4:6])
    pattern=f"{l1[0]}_IW_RAW__0SDV_*_{l1[6]}_{l1[7]}_*"
    l1_rows,l1_info=cmr({"producer_granule_id":L1})
    raw_rows,raw_info=cmr({"producer_granule_id":pattern,
        "options[producer_granule_id][pattern]":"true",
        "temporal":f"{iso(start-timedelta(seconds=25))},{iso(end+timedelta(seconds=25))}"})
    if len(l1_rows)!=2 or not geo(l1_rows[0]).equals(geo(l1_rows[1])):
        raise ValueError("GRDH duplicate catalogue entries incomplete or inconsistent")
    candidates={}
    for r in raw_rows:
        primary=r["producer_granule_id"]
        parts=primary.split("_")
        left,right=map(utc,parts[5:7])
        if left<=start and end<=right:
            candidates.setdefault(primary,[]).append(r)
    ((name,records),)=candidates.items()
    if len(records)!=2 or not geo(records[0]).equals(geo(records[1])):
        raise ValueError("RAW duplicate catalogue entries incomplete or inconsistent")
    pg,pr=geo(l1_rows[0]),geo(records[0])
    ratio=pg.intersection(pr).area/pg.area
    if ratio<0.70:
        raise ValueError("Temporal-candidate nominal footprint overlap below the screening rule")
    uri=next(l["href"] for r in records for l in r["links"] if "/RAW/" in l.get("href","") and l["href"].endswith(".zip"))
    return index,{"grdh":L1,"raw":name,"grdh_catalog_ids":[r["id"] for r in l1_rows],
                  "raw_catalog_ids":[r["id"] for r in records],"grdh_nominal_degree_area_inside_raw_fraction":ratio,
                  "grdh_catalog_transport":l1_info,"raw_catalog_transport":raw_info,
                  "raw_catalog_cover_by_utc_filenames":True,"asf_raw_archive":uri,
                  "published_role":"train" if int(index)<=10 else "test"}


def transport(item):
    i,d=item
    raw=d["raw"]
    _,old=bounded(d["asf_raw_archive"],4096,span=(0,31),redirects=False)
    forwarded=d["asf_raw_archive"].replace("datapool.asf.alaska.edu","sentinel1.asf.alaska.edu")
    _,final=bounded(forwarded,4096,span=(0,31),redirects=False)
    payload,status=bounded(CDSE,100_000,params={"$top":5,"$filter":f"Name eq '{raw}.SAFE'"})
    results=json.loads(payload)["value"]
    status["entries"]=len(results)
    if results:
        (data,)=results
        pid=data["Id"]
        uri=f"{DOWNLOAD}({pid})/$value"
        _,attempt=bounded(uri,4096,span=(0,31),redirects=False)
        status.update({"product_id":pid,"catalog_online":data["Online"],
                       "catalog_content_length":data["ContentLength"],"range_attempt":attempt})
    return i,{"asf_range_initial":old,"asf_range_sentinel1":final,"cdse_catalog":status}


def rfinject_exact(scene, names):
    raw=scene["raw"].split("_")
    prefix="-".join((raw[0].lower(),"iw","raw","s"))
    suffix="-".join(x.lower() for x in raw[5:9])+".zarr"
    stem=("-"+suffix)
    return [n for n in names if n.startswith(prefix+"-") and n.endswith(stem)]


def main():
    products,archive=manual()
    with ThreadPoolExecutor(7) as pool:
        scenes=dict(pool.map(identity,products))
        routes=dict(pool.map(transport,[(k,v) for k,v in scenes.items() if v["published_role"]=="test"]))
    names=json.loads(Path(sys.argv[1]).read_text())
    for scene in scenes.values():
        scene["rfinject_exact_baseline_hits"]=rfinject_exact(scene,names)
    report={"author_archive":archive,"cases":scenes,"author_test_archive_access":routes,
            "rfinject_published_product_count":len(names),
            "annotation_scope":"Independent human SAR analyst labels on released GRDH-derived JPEG frames, with auxiliary AIS and Google Earth correction.",
            "scene_reference_status":"Bounded identity and source access audit. Human box counts aggregated; no waveform read and no individual annotations saved."}
    Path(__file__).with_name("receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({"pairs":len(scenes),"min_nominal_overlap":min(v["grdh_nominal_degree_area_inside_raw_fraction"] for v in scenes.values()),
                      "rfinject_matches":sum(bool(v["rfinject_exact_baseline_hits"]) for v in scenes.values()),
                      "test_access":routes,"archive":archive}))


if __name__=="__main__":
    main()
