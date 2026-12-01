"""Check public parent-product geometry and 16-byte access on one historical observation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import sys
from urllib.parse import urljoin,urlsplit
from xml.etree import ElementTree
import zipfile
import zlib

from shapely import make_valid,segmentize
from shapely.geometry import shape,Polygon
from shapely.ops import transform,unary_union

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/"tools_local")]
from acquire_positive import PublicSession,write_atomic
from pyproj import Transformer

SLC="S1A_IW_SLC__1SDV_20200321T174430_20200321T174457_031777_03AA65_97CA"
GRD="S1A_IW_GRDH_1SDV_20200321T174431_20200321T174456_031777_03AA65_8AB1"
RAW_PREFIX="S1A_IW_RAW__0SDV_"
CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD="https://download.dataspace.copernicus.eu/odata/v1/Products"
CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
PROJECT=Transformer.from_crs(4326,6933,always_xy=True).transform
SLC_ARCHIVE=("https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/resolve/"
             "aa7bb6c451baa2da5d282e224d9ee4f5e95631f5/SLC/validation/"+SLC+".SAFE.zip")
GRD_MANIFEST=("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/3/21/IW/DV/"+GRD+"/manifest.safe")

def get_json(url,params,file):
    if not file.exists():
        with PublicSession() as s:
            r=s.get(url,params=params,timeout=(12,40));r.raise_for_status()
            write_atomic(file,r.content)
    return json.loads(file.read_bytes())

def focused_manifests(cache):
    def read_range(a,b):
        with PublicSession() as sess:
            r=sess.get(SLC_ARCHIVE,params={"zip_metadata_span":f"{a}-{b}"},headers={"Range":f"bytes={a}-{b}"},
                       timeout=(10,30),stream=True)
            with r:
                assert r.status_code==206 and r.headers["Content-Range"].startswith(f"bytes {a}-{b}/")
                data=r.content
        assert len(data)==b-a+1
        return data
    path=cache/"focused_SLC_manifest.safe"
    if not path.exists():
        with PublicSession() as sess:
            with sess.get(SLC_ARCHIVE,headers={"Range":"bytes=-22"},params={"archive_directory":"tail22"},
                          timeout=(10,30),stream=True) as r:
                assert r.status_code==206
                signature,d0,d1,n0,n,cd_size,cd_at,comment=struct.unpack("<4s4H2IH",r.content)
                total=int(r.headers["Content-Range"].split("/")[-1])
        assert signature==b"PK\x05\x06" and d0==d1==comment==0 and n0==n and cd_at+cd_size+22==total
        tail=struct.pack("<4s4H2IH",signature,0,0,n,n,cd_size,0,0)
        with zipfile.ZipFile(BytesIO(read_range(cd_at,cd_at+cd_size-1)+tail)) as z:
            entry,=[v for v in z.infolist() if v.filename.endswith("/manifest.safe")]
        a=entry.header_offset
        h=read_range(a,a+29);assert h[:4]==b"PK\x03\x04"
        nlen,elen=struct.unpack_from("<HH",h,26);a+=30+nlen+elen
        compressed=read_range(a,a+entry.compress_size-1)
        assert entry.compress_type in (0,8)
        data=zlib.decompress(compressed,-15) if entry.compress_type==8 else compressed
        assert len(data)==entry.file_size and zlib.crc32(data)==entry.CRC
        write_atomic(path,data)
    grd=cache/"focused_GRD_manifest.safe"
    if not grd.exists():
        with PublicSession() as s:
            r=s.get(GRD_MANIFEST,timeout=25);r.raise_for_status();write_atomic(grd,r.content)
    result={}
    for tag,meta,url in (("SLC",path,SLC_ARCHIVE),("GRD",grd,GRD_MANIFEST)):
        root=ElementTree.fromstring(meta.read_bytes())
        refs={n.get("name","").split("/")[-1].removesuffix(".SAFE") for n in root.iter()
              if n.get("role")=="Level-0 Product" and RAW_PREFIX in n.get("name","")}
        assert refs
        result[tag]=dict(manifest_bytes=meta.stat().st_size,official_resource_role="Level-0 Product",
                         named_parents=sorted(refs),source=url)
    return result

def probe(url):
    # Stop as soon as the provider advertises an identity service; do not open it.
    hops=[]
    with PublicSession() as s:
        for _ in range(5):
            host=urlsplit(url).hostname
            with s.get(url,headers={"Range":"bytes=0-15","Accept-Encoding":"identity"},
                       stream=True,allow_redirects=False,timeout=(10,28)) as r:
                hops.append(dict(http=r.status_code,host=host))
                if r.is_redirect:
                    nxt=urljoin(url,r.headers["Location"])
                    host2=urlsplit(nxt).hostname or ""
                    if host2=="urs.earthdata.nasa.gov" or "identity" in host2:
                        return dict(hops=hops,redirect_to_login_host=host2,verified_data_bytes=0)
                    if not host2.endswith((".asf.alaska.edu",".asf.earthdatacloud.nasa.gov",".dataspace.copernicus.eu",".amazonaws.com")):
                        return dict(hops=hops,unfollowed_host=host2,verified_data_bytes=0)
                    url=nxt
                    continue
                if r.status_code!=206 or not re.fullmatch(r"bytes 0-15/\d+",r.headers.get("Content-Range","")):
                    return dict(hops=hops,verified_data_bytes=0)
                payload=next(r.iter_content(16),b"")
                return dict(hops=hops,verified_data_bytes=len(payload),valid_ZIP_header=payload.startswith(b"PK\x03\x04"),
                            declared_asset_bytes=int(r.headers["Content-Range"].split("/")[-1]))
    raise ValueError("Unresolved archive redirect chain")

def stamp(s):
    return datetime.fromisoformat(s.replace("Z","+00:00"))

def project(g):
    return transform(PROJECT,segmentize(make_valid(g),.005))

def clock(r):
    return tuple(stamp(r["ContentDate"][k]) for k in ("Start","End"))

def overlap(a,b,c,d):
    return max(0.,(min(b,d)-max(a,c)).total_seconds())

def nasa_foot(entry):
    rings=[]
    for poly in entry["polygons"]:
        for line in poly:
            xy=list(map(float,line.split()))
            rings.append(Polygon(list(zip(xy[1::2],xy[::2]))))
    return project(unary_union(rings))

def run(cache,out):
    cache.mkdir(parents=True,exist_ok=True)
    filter_text=("startswith(Name,'S1A_IW_') and contains(Name,'_031777_03AA65_') and "
                 "ContentDate/Start gt 2020-03-21T17:43:45.000Z and ContentDate/Start lt 2020-03-21T17:45:20.000Z")
    c=get_json(CDSE,{"$filter":filter_text,"$select":"Id,Name,ContentDate,GeoFootprint,ContentLength,Online,S3Path",
                     "$top":1000},cache/"cdse.json")
    n=get_json(CMR,{"provider":"ASF","short_name":"SENTINEL-1A_RAW","temporal":"2020-03-21T17:44:30Z,2020-03-21T17:44:57Z",
                    "page_size":100},cache/"cmr.json")
    assert "@odata.nextLink" not in c
    items={r["Name"].removesuffix(".SAFE"):r for r in c["value"]}
    remote={r["producer_granule_id"]:r for r in n["feed"]["entry"]}
    s,e=clock(items[SLC]);gs,ge=clock(items[GRD])
    focus=project(shape(items[SLC]["GeoFootprint"])); grd=project(shape(items[GRD]["GeoFootprint"]))
    selected={k:v for k,v in items.items() if k.startswith(RAW_PREFIX) and "_031777_03AA65_" in k and overlap(s,e,*clock(v))>0}
    assert set(selected)==set(remote) and len(selected)==3
    polys={}
    rows=[]
    tasks={}
    for k,r in sorted(selected.items()):
        lo,hi=clock(r);a=project(shape(r["GeoFootprint"]));b=nasa_foot(remote[k])
        polys[k]=a
        root=DOWNLOAD+"("+r["Id"]+")"
        cache_name="central_nodes.json" if k.endswith("_F35D") else "nodes_"+k[-4:]+".json"
        nodes=get_json(root+"/Nodes",{},cache/cache_name)
        node,=nodes["result"]
        assert node["ChildrenNumber"]==0 and node["Name"].endswith(".zip")
        links={t["rel"].split("/")[-1]:t["href"] for t in remote[k]["links"] if not t.get("inherited") and t["href"].endswith(".zip")}
        aws=urlsplit(links["s3#"])
        tasks[k]=dict(cdse_whole=root+"/$value",cdse_listed_ZIP_node=root+"/Nodes("+node["Name"]+")/$value",
                      asf_datapool=links["data#"],cmr_listed_cloud_object="https://"+aws.netloc+".s3.us-west-2.amazonaws.com"+aws.path)
        rows.append(dict(product=k,cdse_id=r["Id"],cmr_concept_id=remote[k]["id"],online=r["Online"],
                         raw_time_utc=r["ContentDate"],positive_time_overlap_with_SLC_s=overlap(s,e,lo,hi),
                         positive_time_overlap_with_GRD_s=overlap(gs,ge,lo,hi),
                         fraction_of_SLC_footprint=a.intersection(focus).area/focus.area,
                         fraction_of_GRD_footprint=a.intersection(grd).area/grd.area,
                         NASA_ESA_RAW_footprint_IoU=a.intersection(b).area/a.union(b).area,
                         cdse_metadata_node="ZIP",cdse_node_bytes=node["ContentLength"],
                         nasa_archive_URL=links["data#"],cdse_nodes_URL=root+"/Nodes"))
    targets=[(k,kind,url) for k,dd in tasks.items() for kind,url in dd.items()]
    with ThreadPoolExecutor(6) as ex: responses=list(ex.map(probe,[t[2] for t in targets]))
    acquired={r["product"]:{} for r in rows}
    for (k,kind,_),v in zip(targets,responses):acquired[k][kind]=v
    for r in rows:r["anonymous_range_probes"]=acquired[r["product"]]
    combined=unary_union(list(polys.values()))
    time_breaks=sorted({s,e}|{t for r in selected.values() for t in clock(r) if s<t<e})
    integrated=covered=0.
    for lo,hi in zip(time_breaks,time_breaks[1:]):
        active=[polys[k] for k,v in selected.items() if clock(v)[0]<hi and clock(v)[1]>lo]
        if active:
            duration=(hi-lo).total_seconds()
            covered+=duration
            integrated+=duration*unary_union(active).intersection(focus).area
    old=json.loads((ROOT/"reference_provenance_audit/results.json").read_bytes())["scenes"]["20200321"]
    earlier=json.loads((ROOT/"acquisition_extension/public_access_observed.json").read_bytes())
    assert SLC not in {r["slc_product"] for r in earlier["additional_validation"]}
    assert SLC in json.dumps(earlier["inventory"])
    lineage=focused_manifests(cache)
    common=set(lineage["SLC"]["named_parents"])&set(lineage["GRD"]["named_parents"])
    assert common and common<=set(selected)
    for r in rows:r["named_in_both_focused_manifests"]=r["product"] in common
    report=dict(slc_product=SLC,grd_product=GRD,slc_time_utc=items[SLC]["ContentDate"],grd_time_utc=items[GRD]["ContentDate"],
                previous_catalogued_candidate=True,previous_product_specific_byte_probes=False,
                selected_same_orbit_datatake_IW_DV_with_positive_time_overlap=len(rows),
                area_calculation="EPSG:6933; geodetic boundaries densified to 0.005 degrees; nominal catalogue footprint",
                slc_nominal_area_km2=focus.area/1e6,slc_duration_s=(e-s).total_seconds(),
                union_overlap_with_SLC_duration_s=covered,union_spatial_coverage_of_SLC=combined.intersection(focus).area/focus.area,
                union_spacetime_fraction_of_SLC_constant_footprint=integrated/focus.area/(e-s).total_seconds(),
                verified_RAW_product_range_bytes=sum(v["verified_data_bytes"] for ss in acquired.values() for v in ss.values()),
                focused_manifests=lineage,
                same_scene_separate_upstream_focus_checks=old["archive_16byte_probes"],raw_products=rows)
    write_atomic(out/"results.json",(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.cache.resolve(),a.output.resolve())
