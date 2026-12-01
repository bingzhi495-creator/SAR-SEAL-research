"""Reproduce an anonymous public Sentinel-1 GRD VV header, annotation and native-pixel audit."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from io import BytesIO
import json
import os
from pathlib import Path
import threading
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
import zlib

import numpy as np
import requests
import tifffile
from metadata_binding import verified_xml

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
S3="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
RAW="S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7"
START="20241026T050838";STOP="20241026T050910"
ORBIT=56269;TAKE=int("06E3F0",16)
st=threading.local()


def session():
    if not hasattr(st,"session"):
        s=requests.Session();s.trust_env=False
        s.headers.update({"User-Agent":"Historical-Sentinel-product-audit/1","Accept-Encoding":"identity"})
        st.session=s
    return st.session


def read(url,p=None,byte_range=None):
    if p and p.is_file():
        return p.read_bytes()
    headers={}
    if byte_range:
        start,end=byte_range
        headers["Range"]=f"bytes={start}-{end}"
    for i in range(4):
        try:
            r=session().get(url,headers=headers,timeout=(15,70))
            r.raise_for_status()
            if byte_range and (r.status_code!=206 or len(r.content)!=end-start+1 or
                               not r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/")):
                raise ValueError("Incomplete original image byte range")
            body=r.content
            if p:
                p.parent.mkdir(parents=True,exist_ok=True)
                tmp=p.with_suffix(p.suffix+f".{os.getpid()}.partial");tmp.write_bytes(body);tmp.replace(p)
            return body
        except (requests.RequestException,ValueError):
            if i==3:raise


def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")


def clock(s):
    if "T" in s and "-" not in s:
        return datetime.strptime(s,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    return datetime.fromisoformat(s.rstrip("Z")).replace(tzinfo=timezone.utc).timestamp()


def list_keys(prefix,folders=False):
    kwargs={"list-type":2,"prefix":prefix}
    if folders:kwargs["delimiter"]="/"
    root=ET.fromstring(read(S3+"?"+urlencode(kwargs)))
    assert root.findtext("{*}IsTruncated")=="false"
    return [k.text for k in root.findall("{*}CommonPrefixes/{*}Prefix" if folders else "{*}Contents/{*}Key")]


def native_test(url,path,shape):
    # Actual full-resolution page, nine separated deterministic interior screen locations.
    hdr=read(url+"?native_audit=header",path/"tiff_head.bin",(0,262143))
    with tifffile.TiffFile(BytesIO(hdr)) as t:
        p=t.pages[0]
        assert p.shape==shape and p.dtype.name=="uint16" and p.is_tiled and int(p.compression)==8
        h,w=p.tilelength,p.tilewidth
        ncols=(shape[1]+w-1)//w
        samples=[(int(q*(shape[0]-1)), int(v*(shape[1]-1))) for q in (.25,.5,.75) for v in (.25,.5,.75)]
        keys=sorted({r//h*ncols+c//w for r,c in samples})
        def decode(idx):
            start=int(p.dataoffsets[idx]);size=int(p.databytecounts[idx]);end=start+size-1
            data=read(url+f"?native_audit={start}",path/f"native_{idx}.deflate",(start,end))
            assert len(data)==size
            arr=p.decode(data,idx)[0][0,:,:,0]
            alt=np.frombuffer(zlib.decompress(data),dtype=t.byteorder+"u2").reshape(h,w)
            if int(p.predictor)==2:
                alt=np.cumsum(alt,axis=1,dtype=np.uint16)
            else:
                assert int(p.predictor)==1
            assert np.array_equal(arr,alt)
            return idx,arr
        tiles=dict(ThreadPoolExecutor(4).map(decode,keys))
        data=np.array([tiles[r//h*ncols+c//w][r%h,c%w] for r,c in samples],dtype=np.uint16)
        return dict(native_dtype=p.dtype.name,dimensions=list(p.shape),native_tiled=True,decoded_tiles=len(tiles),
                    checked_pixels=len(data),positive_pixels=int((data>0).sum()),
                    sampled_native_dn_min_median_max=np.percentile(data,[0,50,100]).tolist(),
                    decoded_tiles_positive_pixel_count=int(sum(np.count_nonzero(v) for v in tiles.values())),
                    decoded_tiles_total_pixel_count=int(sum(v.size for v in tiles.values())),
                    alternate_zlib_decode_equal=True,
                    measured_compressed_bytes=sum(int(p.databytecounts[k]) for k in keys))


def check(prefix):
    name=prefix.strip("/").split("/")[-1]
    f=name.split("_"); assert f[0:4]==["S1A","IW","GRDH","1SDV"] and int(f[6])==ORBIT and int(f[7],16)==TAKE
    folder=LOCAL/name
    keys=list_keys(prefix)
    for member in ("annotation/iw-vv.xml","measurement/iw-vv.tiff","manifest.safe"):
        assert prefix+member in keys
    xml,xml_source=verified_xml(S3+prefix+"annotation/iw-vv.xml",folder/"annotation_vv.xml","product")
    manifest,manifest_source=verified_xml(S3+prefix+"manifest.safe",folder/"manifest.safe","XFDU")
    h=xml.find("adsHeader");im=xml.find(".//imageInformation")
    assert [h.findtext(k) for k in ("missionId","mode","productType","polarisation")]==["S1A","IW","GRD","VV"]
    assert int(h.findtext("absoluteOrbitNumber"))==ORBIT and int(h.findtext("missionDataTakeId"))==TAKE
    t0,t1=h.findtext("startTime"),h.findtext("stopTime")
    assert abs(clock(t0)-clock(f[4]))<1.1 and abs(clock(t1)-clock(f[5]))<1.1
    members=[a.attrib.get("href","") for a in manifest.iter() if a.tag.split("}")[-1]=="fileLocation"]
    original_vv=[m for m in members if "/measurement/" in m and "-grd-vv-" in m and m.endswith(".tiff")]
    assert len(original_vv)==1
    aux_ins=set(value.rsplit("/",1)[-1] for element in manifest.iter() for value in element.attrib.values() if "S1A_AUX_INS_" in value)
    assert len(aux_ins)==1
    r=xml.findall(".//geolocationGridPoint");rc=[(int(k.findtext("line")),int(k.findtext("pixel"))) for k in r]
    y,x=map(np.unique,zip(*rc))
    assert len(x)*len(y)==len(set(rc))==len(rc)
    w,hh=int(im.findtext("numberOfSamples")),int(im.findtext("numberOfLines"))
    assert min(x)==min(y)==0 and max(x)==w-1 and max(y)==hh-1
    swath=[dict(swath=q.findtext("swath"),bounds_count=len(q.findall(".//swathBounds")))
           for q in xml.findall(".//swathMergeList/swathMerge")]
    assert {v["swath"] for v in swath}=={"IW1","IW2","IW3"}
    stac_url="https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/"+name.rsplit("_",1)[0]
    stac=json.loads(read(stac_url,folder/"stac.json"))
    props=stac["properties"];href=stac["assets"]["vv"]["href"]
    assert href=="s3://sentinel-s1-l1c/"+prefix+"measurement/iw-vv.tiff" and props["sat:absolute_orbit"]==ORBIT
    assert props["platform"]=="sentinel-1a" and "VV" in props["sar:polarizations"]
    url=S3+prefix+"measurement/iw-vv.tiff"
    return dict(product=name,start_utc=t0,stop_utc=t1,nominal_integer_product_name_overlap_s=max(0.,min(clock(t1),clock(STOP))-max(clock(t0),clock(START))),
        absolute_orbit=ORBIT,relative_orbit=props["sat:relative_orbit"],polarization="VV",datatake_hex=f[7],
        native_pixel_spacing_m=[float(im.findtext("azimuthPixelSpacing")),float(im.findtext("rangePixelSpacing"))],
        geolocation_grid_shape=[len(y),len(x)], swaths=swath,orbit_vectors=len(xml.findall(".//orbitList/orbit")),
        tie_point_two_way_range_seconds=[min(float(k.findtext("slantRangeTime")) for k in r),max(float(k.findtext("slantRangeTime")) for k in r)],
        measurement_url=url,annotation_url=S3+prefix+"annotation/iw-vv.xml",stac_url=stac_url,
        validated_metadata={"annotation":xml_source,"manifest":manifest_source},
        manifest_url=S3+prefix+"manifest.safe",aux_instrument_product=next(iter(aux_ins)),
        manifest_original_vv_member=original_vv[0],native_check=native_test(url,folder,(hh,w)))


def main():
    prefixes=list_keys("GRD/2024/10/26/IW/DV/S1A_IW_GRDH_1SDV_20241026T050",True)
    selected=[]
    for p in prefixes:
        f=p.strip("/").split("/")[-1].split("_")
        if f[6:8]==["056269","06E3F0"] and f[4]<STOP and f[5]>START:selected.append(p)
    assert selected
    with ThreadPoolExecutor(3) as pool:
        out=list(pool.map(check,sorted(selected)))
    packet_audit=HERE/"burst_audit.json"
    if packet_audit.exists():
        matched=json.loads(packet_audit.read_text(encoding="utf8"))
        assert matched["raw_product"]==RAW and matched["exact_raw_ends_checked"]==36
        first=min(clock(row["first_utc"]) for row in matched["groups"])
        last=max(clock(row["last_utc"]) for row in matched["groups"])
        for row in out:
            row["measured_packet_envelope_overlap_s"]=max(0.,min(clock(row["stop_utc"]),last)-max(clock(row["start_utc"]),first))
    save(HERE/"grd_audit.json",dict(raw_product=RAW,unmodified_measured_polarization="VV",number_of_grd_slices=len(out),records=out))


if __name__=="__main__":main()
