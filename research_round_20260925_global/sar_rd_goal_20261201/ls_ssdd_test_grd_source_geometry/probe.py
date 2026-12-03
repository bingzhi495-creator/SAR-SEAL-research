"""Verify the public source GRD geometry and author image metadata for LS-SSDD 14/15."""
import io
import json
import re
import runpy
import struct
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

HERE=Path(__file__).resolve().parent
SOURCE=runpy.run_path(str(HERE.parent/"ls_ssdd_whole_scene_l0_admission/probe.py"))
CEILING=196_608
IDS={
    "14":"S1A_IW_GRDH_1SDV_20200618T020711_20200618T020736_033065_03D491_EC43",
    "15":"S1A_IW_GRDH_1SDV_20200616T181812_20200616T181837_033046_03D3F4_9027",
}
AWS="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com"
STAC="https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/"


def size(url):
    """Select a complete metadata suffix without fetching a full annotation."""
    with SOURCE["PublicSession"]() as s, s.head(url, timeout=(6,16)) as r:
        r.raise_for_status()
        return int(r.headers["Content-Length"])


def s3_range(url, lo, hi, total=None):
    blob, h=SOURCE["bounded"](url, hi-lo+1, span=(lo,hi))
    m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",h["content_range"] or "")
    if h["status"]!=206 or not m or (int(m[1]),int(m[2]))!=(lo,hi) or len(blob)!=hi-lo+1:
        raise ValueError("Invalid AWS object range")
    if total is not None and int(m[3])!=total:
        raise ValueError("AWS object length changed")
    return blob,h|{"object_bytes":int(m[3])}


def image_ifd(blob):
    if blob[:4]!=b"II\x2a\x00":
        raise ValueError("Unexpected source COG TIFF format")
    offset=struct.unpack_from("<I",blob,4)[0]
    count=struct.unpack_from("<H",blob,offset)[0]
    tags={}
    for i in range(count):
        tag,kind,num,val=struct.unpack_from("<HHII",blob,offset+2+12*i)
        tags[tag]=(kind,num,val)
    width,height=[tags[k][2] for k in (256,257)]
    return {"width_height":[width,height],"ifd0_tile_shape_wh":[tags[k][2] for k in (322,323)],
            "tiepoint_doubles":tags.get(33922,(None,0,None))[1],
            "primary_ifd_geo_tags_present":[i for i in (33550,33922,34264,34735,34736,34737) if i in tags]}


def public_grd(item):
    i,name=item
    t=datetime.strptime(name.split("_")[4],"%Y%m%dT%H%M%S")
    base=f"{AWS}/GRD/{t.year}/{t.month}/{t.day}/IW/DV/{name}"
    landing=STAC+name.rsplit("_",1)[0]
    blob, http=SOURCE["bounded"](landing,25_000)
    j=json.loads(blob)
    a,f,c=(j["assets"][k]["href"] for k in ("schema-product-vv","safe-manifest","vv"))
    if (j["properties"]["s1:product_identifier"]!=name or
            [a,f,c]!=["s3://sentinel-s1-l1c"+base[len(AWS):]+"/"+x for x in
                      ("annotation/iw-vv.xml","manifest.safe","measurement/iw-vv.tiff")]):
        raise ValueError("STAC did not return exactly the agreed source archives")
    annotation=base+"/annotation/iw-vv.xml"
    length=size(annotation)
    head,h1=s3_range(annotation,0,16383,length)
    tail,h2=s3_range(annotation,length-CEILING,length-1,length)
    g=re.search(rb'<geolocationGridPointList count="(\d+)">(.*?)</geolocationGridPointList>',tail,re.S)
    points=ElementTree.fromstring(b"<pts>"+g[2]+b"</pts>")
    xs=[int(p.findtext("pixel")) for p in points]
    ys=[int(p.findtext("line")) for p in points]
    attrs={k.decode():v.decode() for k,v in re.findall(
           rb"<(missionId|productType|polarisation|mode|startTime|stopTime|absoluteOrbitNumber)>([^<]+)</\1>",head)}
    if attrs["absoluteOrbitNumber"]!=str(int(name.split("_")[-3])) or attrs["polarisation"]!="VV":
        raise ValueError("Annotation mode or identity format mismatch")
    header,h3=s3_range(base+"/measurement/iw-vv.tiff",0,32767)
    ifd=image_ifd(header)
    if ifd["width_height"]!=[max(xs)+1,max(ys)+1] or len(points)!=int(g[1]):
        raise ValueError("TIFF and annotation grid mismatch")
    manifest,mh=SOURCE["bounded"](base+"/manifest.safe",40_000)
    xml=ElementTree.fromstring(manifest)
    if not xml.tag.endswith("XFDU"):
        raise ValueError("The official manifest was not decodable")
    return i,{"product":name,"stac":http|{"url":landing,"epsg":j["properties"].get("proj:epsg"),
              "verified_asset_keys":["schema-product-vv","safe-manifest","vv"]},
              "ann_head":h1,"ann_tail":h2,"measurement_prefix":h3|ifd,
              "manifest":mh,"annotation_fields":attrs,"gcp_count":len(points),
              "gcp_unique_cols_rows":[len(set(xs)),len(set(ys))],
              "gcp_wgs84_extent_wsen":[min(float(p.findtext("longitude")) for p in points),
                min(float(p.findtext("latitude")) for p in points),max(float(p.findtext("longitude")) for p in points),
                max(float(p.findtext("latitude")) for p in points)]}


def author_member(job):
    info,central_offset=job
    if info.filename.endswith(".xml"):
        tree=ElementTree.fromstring(SOURCE["author_member"](info,central_offset))
        return info.filename,{"top_level_tags":sorted({c.tag for c in tree}),
                             "box_tags":sorted({c.tag for b in tree.findall("object/bndbox") for c in b})}
    lo=central_offset+info.header_offset
    block=SOURCE["archive_range"](lo,lo+65_535)
    signature,*_,n,x=struct.unpack_from("<4s5H3L2H",block)
    if signature!=b"PK\x03\x04" or block[30:30+n].decode()!=info.filename:
        raise ValueError("Unexpected author ZIP file header")
    prefix=block[30+n+x:]
    jpg=zlib.decompressobj(-15).decompress(prefix,262_144) if info.compress_type==8 else prefix
    if jpg[:2]!=b"\xff\xd8":
        raise ValueError("Invalid JPEG header")
    tags,width_height=[],None
    i=2
    while i+4<=len(jpg) and jpg[i]==255:
        code=jpg[i+1]
        length=int.from_bytes(jpg[i+2:i+4],"big")
        if code==218:
            return info.filename,{"width_height":width_height,"read_through_start_of_scan":True,
                                  "application_markers":tags,"archive_prefix_bytes":len(block)}
        if code in (192,194):
            width_height=list(struct.unpack_from(">HH",jpg,i+5)[::-1])
        if 224<=code<=239 or code==254:
            tags.append({"marker":f"0x{code:02x}",
                         "signature":jpg[i+4:i+min(length+2,29)].split(b"\x00",1)[0].decode("ascii","replace")})
        i+=length+2
    raise ValueError("Bounded JPEG prefix did not reach the start of image scan")


def local_directory(path):
    with Path(path).open("rb") as f:
        f.seek(-2_338_792,2)
        return f.read(2_338_792)


def main():
    directory=local_directory(sys.argv[1])
    with zipfile.ZipFile(io.BytesIO(directory)) as z:
        names=z.namelist()
        targets=[i for i in z.infolist() if re.search(
                 r"/(JPEGImages(?:_VH)?|Annotations)/(14|15)(?:[-_]VH)?\.(jpg|xml)$",i.filename,re.I)]
    if len(targets)!=6 or len(names)!=18_061:
        raise ValueError("Cached author original directory differs from the accepted scope")
    central_offset=SOURCE["ARCHIVE_BYTES"]-len(directory)
    suffixes=sorted({Path(n).suffix for n in names if not n.endswith("/")})
    sides=[n for n in names if re.search(r"\.(jgw|wld|prj|aux\.xml|tfw|kml|shp|geojson|vrt)$",n,re.I)]
    with ThreadPoolExecutor(8) as pool:
        official=pool.map(public_grd,IDS.items())
        author=pool.map(author_member,[(m,central_offset) for m in targets])
        receipt={"public_grd":dict(official),"author_jpeg_and_annotation":dict(author),
                 "author_directory":{"members":len(names),"external_georeference_sidecars":len(sides),"file_suffixes":suffixes},
                 "scope":"Existing authors' original ZIP index, bounded anonymous public source geometry and original JPEG metadata; no image pixels or original boxes stored."}
    (HERE/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
