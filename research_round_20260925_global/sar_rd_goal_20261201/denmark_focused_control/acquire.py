"""Acquire the anonymous VH GRD slice containing the raw-time midpoint and check its official annotation."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import tifffile

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession

HOST="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
BUCKET_PREFIX="GRD/2024/4/3/IW/DV/S1A_IW_GRDH_1SDV_20240403T0524"
MID="20240403T052450"


def fetch(url, **options):
    with PublicSession() as session:
        r=session.get(url,timeout=(15,90),**options)
        r.raise_for_status()
        return r


def run():
    LOCAL.mkdir(parents=True,exist_ok=True)
    listing=ET.fromstring(fetch(HOST,params={"list-type":2,"delimiter":"/","prefix":BUCKET_PREFIX,"max-keys":1000}).content)
    names=[n.text for n in listing.findall(".//{*}CommonPrefixes/{*}Prefix")]
    selected=[p for p in names if p.split("/")[-2].split("_")[4]<=MID<=p.split("/")[-2].split("_")[5]
              and "_053265_0674B9_" in p]
    if len(selected)!=1:
        raise ValueError("No unique GRD slice containing the midpoint")
    base=HOST+selected[0]
    annotation=fetch(base+"annotation/iw-vh.xml").content
    doc=ET.fromstring(annotation)
    if doc.findtext(".//adsHeader/polarisation")!="VH" or doc.findtext(".//adsHeader/mode")!="IW":
        raise ValueError("Wrong polarization or mode")
    (LOCAL/"annotation.xml").write_bytes(annotation)
    image=LOCAL/"measurement.tif"
    url=base+"measurement/iw-vh.tiff"
    head=fetch(url,headers={"Range":"bytes=0-0"},params={"window":"length"})
    if head.status_code!=206 or not head.headers["Content-Range"].startswith("bytes 0-0/"):
        raise ValueError("Range protocol unavailable")
    length=int(head.headers["Content-Range"].split("/")[-1])
    etag=head.headers["ETag"]
    if not image.exists():
        stride=4<<20
        def chunk(i):
            end=min(i+stride,length)-1
            for attempt in range(3):
                try:
                    r=fetch(url,headers={"Range":f"bytes={i}-{end}","If-Match":etag},params={"part":i})
                    if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {i}-{end}/{length}" or len(r.content)!=end-i+1 or r.headers["ETag"]!=etag:
                        raise ValueError("Inconsistent ranged GRD")
                    return r.content
                except Exception:
                    if attempt==2:
                        raise
        tmp=image.with_suffix(".partial")
        with ThreadPoolExecutor(max_workers=6) as workers, tmp.open("wb") as stream:
            for data in workers.map(chunk,range(0,length,stride)):
                stream.write(data)
        os.replace(tmp,image)
    if image.stat().st_size!=length:
        raise ValueError("Source TIFF size changed")
    with tifffile.TiffFile(image) as t:
        p=t.pages[0]
        h,w=p.shape
        if (h,w)!=(int(doc.findtext(".//numberOfLines")),int(doc.findtext(".//numberOfSamples"))) or p.dtype!=np.uint16:
            raise ValueError("TIFF extent disagrees with official product annotation")
        dst=LOCAL/"amplitude.npy"
        buffer=np.lib.format.open_memmap(dst,mode="w+",dtype=np.uint16,shape=(h,w))
        p.asarray(out=buffer)
        buffer.flush()
        del buffer
    summary=dict(product=selected[0].rstrip("/").split("/")[-1],archive_bytes=length,etag=etag,
                 shape=[h,w],sar_mode="IW",polarization="VH",source="AWS Sentinel-1 GRD open mirror",
                 azimuth_pixel_spacing_m=float(doc.findtext(".//azimuthPixelSpacing")),range_pixel_spacing_m=float(doc.findtext(".//rangePixelSpacing")),
                 scope="one complete focused GRD measurement; not native RD")
    (OUT/"source.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
