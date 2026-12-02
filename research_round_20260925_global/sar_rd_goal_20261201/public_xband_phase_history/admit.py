"""Check two historical civilian CPHD/SICD pairs using bounded anonymous reads. No image generation."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote,urljoin
from xml.etree import ElementTree as ET
import argparse
import json
import re
import sys

import numpy as np
import requests
from scipy.optimize import minimize_scalar
from shapely.geometry import Polygon,shape,mapping

HERE=Path(__file__).resolve().parent
DATA=Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201")/HERE.name/"private"
CAT="https://capella-open-data.s3.us-west-2.amazonaws.com/stac/"
UM="https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/"
CASE="2024-12-21-15-56-18_UMBRA-08"
PORT="sar-data/tasks/Port of Savannah, Georgia, United States/"
MEDIA="https://www.capellaspace.com/solution/sar-data"
CC="https://creativecommons.org/licenses/by/4.0/legalcode.en"
CC0="https://creativecommons.org/publicdomain/zero/1.0/legalcode.en"
S=requests.Session()
S.auth=lambda r:r


def get(url,path,span=None,cap=4_000_000):
    side=path.with_suffix(path.suffix+".receipt")
    if path.exists() and side.exists():
        raw=path.read_bytes();rec=json.loads(side.read_bytes())
        assert sha256(raw).hexdigest()==rec["sha256"] and rec["url"]==url
        assert rec["range"]==(list(span) if span else None)
        return raw,rec
    headers={"Accept-Encoding":"identity"}
    if span:
        headers["Range"]=f"bytes={span[0]}-{span[1]}"
        assert span[1]-span[0]+1<=cap
    # Distinct cache keys avoid middleware using a cached partial response for a different range.
    q=url+(("&" if "?" in url else "?")+f"verify_bytes={span[0]}-{span[1]}" if span else "")
    with S.get(q,headers=headers,stream=True,timeout=(15,45)) as r:
        r.raise_for_status()
        cr=r.headers.get("Content-Range","")
        if span:
            assert r.status_code==206 and cr.startswith(f"bytes {span[0]}-{span[1]}/")
        out=bytearray()
        for chunk in r.iter_content(131072):
            out.extend(chunk)
            assert len(out)<=cap
        raw=bytes(out)
        if span:assert len(raw)==span[1]-span[0]+1
        total=int(cr.rsplit("/",1)[-1]) if span else len(raw)
        rec=dict(url=url,range=list(span) if span else None,status=r.status_code,total=total,etag=r.headers.get("ETag"),
                 accessed_utc=datetime.now(timezone.utc).isoformat(),sha256=sha256(raw).hexdigest())
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".partial");tmp.write_bytes(raw);tmp.replace(path)
    side.write_text(json.dumps(rec),encoding="utf8")
    return raw,rec


def document(url,path):
    return json.loads(get(url,path)[0])


def clean(block):
    root=ET.fromstring(block)
    for el in root.iter():
        el.tag=el.tag.split("}")[-1]
    return root


def coords(el):
    return np.array([float(el.findtext(x)) for x in ("X","Y","Z")])


def cornerpoly(root,path):
    ring=root.find(path)
    assert ring is not None
    p=Polygon([(float(v.findtext("Lon")),float(v.findtext("Lat"))) for v in ring])
    assert p.is_valid and p.area>0
    return p


def us_date():
    d=DATA/"umbra";d.mkdir(parents=True,exist_ok=True)
    pre=PORT+"7019cb54-9e03-45ea-84b9-266eccbc7aeb/"+CASE+"/"+CASE
    listing=ET.fromstring(get(UM+"?list-type=2&prefix="+quote(PORT,safe=""),d/"catalog_listing.xml")[0])
    keys={v.findtext("{*}Key"):int(v.findtext("{*}Size")) for v in listing.findall("{*}Contents")}
    assert listing.findtext("{*}IsTruncated")=="false" and all(pre+ext in keys for ext in ("_CPHD.cphd","_SICD.nitf","_GEC.tif",".stac.v2.json"))
    stem=UM+quote(pre);stac=document(stem+".stac.v2.json",d/"item.json")
    metadata=document(stem+"_METADATA.json",d/"extended.json")
    baseline=[k for k in keys if k.endswith("_CPHD.cphd") and k.rsplit("/",1)[-1][:4]<'2025']
    assert pre+"_CPHD.cphd" in baseline
    gec=get(stem+"_GEC.tif",d/"gec.head",(0,2047))
    assert gec[0][:2] in (b"II",b"MM")
    return stem+"_CPHD.cphd",stem+"_SICD.nitf",stac,dict(
        public_catalogue=stem+".stac.v2.json",geocoded_image=stem+"_GEC.tif",geocoded_size_bytes=gec[1]["total"],
        named_commercial_port_folder=True,pre2025_CPHDS_in_named_folder=len(baseline),publisher_source="https://registry.opendata.aws/umbra-open-data/",
        metadata_title=metadata.get("productName"),utc_stac=[stac["properties"][k] for k in ("start_datetime","end_datetime")])


def italy_date():
    d=DATA/"capella";d.mkdir(parents=True,exist_ok=True)
    collection=CAT+"capella-open-data-by-use-case/capella-open-data-maritime/collection.json"
    j=document(collection,d/"civil_catalog.json")
    sets={}
    for k in ("SICD","CPHD"):
        a,=[q for q in j["links"] if q["rel"]=="item" and "20240816153121" in q["href"] and f"_{k}_" in q["href"]]
        url=urljoin(collection,a["href"]); item=document(url,d/(k+".item.json"))
        sets[k]=(url,item,item["assets"]["HH"]["href"].replace("capella-open-data.s3.amazonaws.com","capella-open-data.s3.us-west-2.amazonaws.com"))
    a,b=sets["SICD"][1],sets["CPHD"][1]
    assert a["properties"]["capella:collect_id"]==b["properties"]["capella:collect_id"]
    assert shape(a["geometry"]).is_valid and shape(b["geometry"]).is_valid
    return sets["CPHD"][2],sets["SICD"][2],a,dict(public_catalogue=collection,focused_item=sets["SICD"][0],
        phase_history_item=sets["CPHD"][0],matched_provider_collect_id=True,publisher_gallery=MEDIA,provider_category="Maritime Awareness, Venice, 16 August 2024",
        collection_license_value=j["license"],collection_license_links=[q["href"] for q in j["links"] if q["rel"]=="license"],
        utc_stac=[a["properties"].get(k) for k in ("start_datetime","end_datetime")])


def check(kind,bundle):
    from pyproj import Geod
    cp,sic,stac,notes=bundle
    d=DATA/kind
    head,crec=get(cp,d/"cphd.head",(0,1023))
    header=head.partition(b"\x0c\n")[0].decode().splitlines();assert header[0].startswith("CPHD/")
    v=dict(row.split(" := ",1) for row in header[1:] if " := " in row)
    size,offset=int(v["XML_BLOCK_SIZE"]),int(v["XML_BLOCK_BYTE_OFFSET"])
    xml,_=get(cp,d/"cphd.xml",(offset,offset+size-1))
    x=clean(xml);data=x.find("Data");chan,=data.findall("Channel")
    nv,nc=[int(chan.findtext(s)) for s in ("NumVectors","NumSamples")]
    n=int(data.findtext("NumBytesPVP"));names={k.tag:k for k in x.find("PVP")}
    pivot=int(v["PVP_BLOCK_BYTE_OFFSET"])+int(chan.findtext("PVPArrayByteOffset"))
    samples=[]
    for i in (0,nv//2,nv-1):
        raw,_=get(cp,d/f"pvp_{i}.bin",(pivot+i*n,pivot+(i+1)*n-1))
        row={}
        for k in ("TxTime","TxPos","RcvTime","RcvPos","SRPPos"):
            m=names[k];ln=int(m.findtext("Size"));start=int(m.findtext("Offset"))*8
            assert m.findtext("Format") in ("F8","X=F8;Y=F8;Z=F8;")
            value=np.frombuffer(raw[start:start+ln*8],dtype=">f8");assert np.all(np.isfinite(value))
            row[k]=float(value[0]) if ln==1 else value
        samples.append(row)
    dtype={"CI2":">i1","CI4":">i2","CF8":">f4"}[data.findtext("SignalArrayFormat")]
    step=np.dtype(dtype).itemsize*2
    offset=int(v["SIGNAL_BLOCK_BYTE_OFFSET"])+int(chan.findtext("SignalArrayByteOffset"))+(nv//2*nc+nc//2)*step
    raw,_=get(cp,d/"signal.bin",(offset,offset+128*step-1));a=np.frombuffer(raw,dtype=dtype)
    assert np.isfinite(a).all() and np.count_nonzero(a)>0
    h,srec=get(sic,d/"sicd.head",(0,2047));assert h[:9]==b"NITF02.10" and h[119:120]==b"U"
    length=int(h[342:354]);assert length==srec["total"]
    hl=int(h[354:360]);num=int(h[360:363]);assert num>0
    imhdr=int(h[363:369]);imsize=int(h[369:379])
    offset=hl+imhdr+imsize//2;raw,_=get(sic,d/"image.bin",(offset,offset+2047))
    assert any(raw)
    tail,_=get(sic,d/"sicd.tail",(length-262144,length-1))
    match=re.search(rb"<SICD\b.*?</SICD>",tail,re.S);assert match is not None
    s=clean(match.group());(d/"sicd.xml").write_bytes(match.group())
    def text(z,name):return z.findtext(name)
    collector=x.findtext("CollectionID/CollectorName");scollector=s.findtext("CollectionInfo/CollectorName")
    core=x.findtext("CollectionID/CoreName");score=s.findtext("CollectionInfo/CoreName")
    first=x.findtext("Global/Timeline/CollectionStart");clock=s.findtext("Timeline/CollectStart")
    t=lambda string:datetime.fromisoformat(string.replace("Z","+00:00"))
    # Different processor products may legitimately use different core names. Require collector,
    # provider collect id if present, intersection and bounded differences in actual pulse times.
    norm=lambda value:value.lower().replace("-radar-","-")
    assert norm(collector)==norm(scollector)
    dt=(t(first)-t(clock)).total_seconds();duration=float(s.findtext("Timeline/CollectDuration"))
    tx=np.array([p["TxTime"] for p in samples]);rx=np.array([p["RcvTime"] for p in samples])
    delay=rx-tx
    assert np.all(np.diff(tx)>0) and np.all((delay>0)&(delay<.1))
    bounds=[float(x.findtext("Global/Timeline/"+a)) for a in ("TxTime1","TxTime2")]
    assert np.max(abs(tx[[0,-1]]-bounds))<.01
    positions=np.array([p["TxPos"] for p in samples]);scps=np.array([p["SRPPos"] for p in samples])
    srp_scp=np.linalg.norm(scps-coords(s.find("GeoData/SCP/ECF")),axis=1)
    transit=np.array([(np.linalg.norm(p["TxPos"]-p["SRPPos"])+np.linalg.norm(p["RcvPos"]-p["SRPPos"]))/299792458 for p in samples])
    # Time conventions may be referenced to SRP depending on provider. Keep numerical discrepancies.
    ca=cornerpoly(x,"SceneCoordinates/ImageAreaCornerPoints");sa=cornerpoly(s,"GeoData/ImageCorners")
    from shapely import force_2d
    td=force_2d(shape(stac["geometry"]))
    shared=ca.intersection(sa).intersection(td);assert not shared.is_empty
    geod=Geod(ellps="WGS84");area=lambda g:abs(geod.geometry_area_perimeter(g)[0])/1e6
    ratio=area(ca.intersection(sa))/area(ca.union(sa))
    assert ratio>.45
    arp=s.find("Position/ARPPoly")
    coefficients=[]
    for dim in ("X","Y","Z"):
        arr=sorted((int(v.get("exponent1")),float(v.text)) for v in arp.find(dim))
        assert [i for i,_ in arr]==list(range(len(arr)))
        coefficients.append(np.array([v for i,v in arr]))
    evalpos=lambda t:np.stack([np.polynomial.polynomial.polyval(t,co) for co in coefficients],axis=-1)
    arp_scan=[]
    for t0,pos in zip(tx,positions):
        fit=minimize_scalar(lambda z:np.linalg.norm(evalpos(z)-pos),bounds=(-1,duration+1),method="bounded",
                            options={"xatol":1e-7})
        arp_scan.append((float(fit.x),float(fit.fun)))
    overlap=max(0.,min(dt+tx[-1],duration)-max(dt+tx[0],0))
    (d/"common_geometry.geojson").write_text(json.dumps(mapping(shared)),encoding="utf8")
    return dict(**notes,CPHD=cp,SICD=sic,platform=collector,cphd_version=header[0],sicd_container="NITF02.10",
        exact_same_core_name=(core==score),collector_labels=[collector,scollector],start_cphd_utc=first,start_sicd_utc=clock,cphd_start_minus_sicd_s=dt,
        overlap_using_literal_time_origins_s=float(overlap),
        literal_clock_eligible_for_event_matching=bool(abs(dt)<.01 and overlap>.95*duration),
        independently_nearest_SICD_ARP_time_s_for_three_PVP_vectors=[v[0] for v in arp_scan],
        independently_nearest_SICD_ARP_delta_m_for_three_PVP_vectors=[v[1] for v in arp_scan],
        sicd_duration_s=duration,cphd_transmit_seconds_from_collection_start=tx[[0,-1]].tolist(),
        first_last_tx_minus_sicd_interval_endpoints_s=[float(dt+tx[0]),float(dt+tx[-1]-duration)],
        cphd_domain=x.findtext("Global/DomainType"),cphd_sgn=x.findtext("Global/SGN"),
        cphd_signal_format=data.findtext("SignalArrayFormat"),channel_shape=[nv,nc],
        polarization_cphd=[x.findtext("Channel/Parameters/Polarization/TxPol"),x.findtext("Channel/Parameters/Polarization/RcvPol")],
        polarization_sicd=s.findtext("ImageFormation/TxRcvPolarizationProc"),sicd_image_algo=s.findtext("ImageFormation/ImageFormAlgo"),
        sicd_shape=[int(s.findtext("ImageData/"+k)) for k in ("NumRows","NumCols")],sicd_pixel_type=s.findtext("ImageData/PixelType"),
        pvp_record_count=3,pvp_record_size=n,pvp_receive_minus_transmit_ms=(delay*1000).tolist(),
        tx_srp_rcv_path_time_discrepancy_abs_us=(abs(transit-delay)*1e6).tolist(),SRP_minus_SICD_scene_center_distance_m=srp_scp.tolist(),
        first_last_tx_position_separation_m=float(np.linalg.norm(positions[-1]-positions[0])),
        native_cphd_128_complex_samples_nonzero_real_or_imag=int(np.sum(np.any(a.reshape(-1,2)!=0,axis=1))),
        sample_sicd_payload_nonzero_bytes=int(np.count_nonzero(np.frombuffer(raw,dtype="u1"))),
        nominal_footprint_km2={"CPHD":area(ca),"SICD":area(sa),"STAC":area(td),"three_way_intersection":area(shared)},
        CPHD_SICD_footprint_iou=ratio,raw_asset_size_bytes={"CPHD":crec["total"],"SICD":srec["total"]})


def run(project):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    DATA.mkdir(parents=True,exist_ok=True)
    terms={
        "CC_BY_4.0":CC,"CC0_1.0":CC0,
        "Capella_provider_terms":"https://support.capellaspace.com/what-is-the-licensing-for-capellas-open-data",
        "Umbra_attribution":"https://registry.opendata.aws/umbra-open-data/","NOAA":"https://coast.noaa.gov/accessais/",
        "NOAA_2024_OCM":"https://www.fisheries.noaa.gov/inport/item/73064",
        "NOAA_2024_federal_catalog_license":"https://catalog.data.gov/dataset/nationwide-automatic-identification-system-2024"}
    records={}
    for tag,url in terms.items():
        _,receipt=get(url,DATA/"terms"/(tag+".html"));records[tag]={k:receipt[k] for k in ("url","sha256","accessed_utc")}
    result={k:check(k,func()) for k,func in (("umbra",us_date),("capella",italy_date))}
    result.update(terms=records,primary="umbra",selection="Named commercial US port, paired open assets, before 2025, official historical AIS archive day. Secondary is a directly publisher-labelled European civilian lagoon, using the historical Maritime collection. No competitive screening of signal brightness.",
        license_scope="Commercial-provider open imagery credited to Umbra or Capella Space under CC BY 4.0. Retain appropriate attribution, license link and modification notice, no endorsement or new legal/technical restrictions. Capella also directs compliance with US export/sanction restrictions. NOAA public historical data use the CC0 1.0 dedication. Product bytes and third-party terms are kept only locally.",
        processing_boundary="CPHD is compensated phase history with its own domain and sampling; SICD is focused imagery. Shared timestamps, collection keys and intersecting scene coverage establish product provenance; they do not identify individual RD returns.")
    (HERE/"admission.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);run(p.parse_args().project)

