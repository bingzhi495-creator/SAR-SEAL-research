"""Bounded sources for physically modeled open Baltic native support."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import zlib
import runpy

import numpy as np
import requests
import tifffile
from scipy.interpolate import CubicHermiteSpline
from shapely.geometry import Polygon
from zstandard import ZstdDecompressor

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
API=runpy.run_path(str(BASE/"swansea_iw2_water_support"/"sources.py"))
GEO=API["GEO"]
SOURCE=API["SOURCE"]
SOURCE.EPOCH=datetime(2025,7,24,5,0,tzinfo=timezone.utc)
GPS=(SOURCE.EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
RAW="S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996"
GRD="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/7/24/IW/DV/"
GRDS=("S1A_IW_GRDH_1SDV_20250724T045959_20250724T050024_060221_077BCD_6B29",
      "S1A_IW_GRDH_1SDV_20250724T050024_20250724T050049_060221_077BCD_2A91")
ROOT="https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/s1a-iw-raw-s-vv-20250724t045956-20250724t050028-060221-077bcd.zarr/"
ORBIT="https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20250813T070625_V20250723T225942_20250725T005942.EOF"
GROUPS=(25,31)
TITLES=("S1_264940_IW3_20250724T050017_VV_F02A-BURST",
        "S1_264942_IW3_20250724T050023_VV_F02A-BURST")
BOUNDS=(17.13,54.83,18.55,55.50)
EOP="https://maia.usno.navy.mil/ser7/finals2000A.all"
C=GEO.C
TARGET_ROWS=slice(724,788)
OCN="S1A_IW_OCN__2SDV_20250724T045959_20250724T050024_060221_077BCD_505B"
EOPF="https://stac.core.eopf.eodc.eu/collections/sentinel-1-l2-ocn/items/"
EOPF_POSITIVE="S1A_IW_OCN__2SDV_20250725T054423_20250725T054448_060236_077C52_B0C4"
INS="S1A_AUX_INS_V20231201T000000_G20250116T092837"
CAL="S1A_AUX_CAL_V20190228T092500_G20240327T102320"
SCALE=500


def read_range(u,start,stop,kind="metadata"):
    with requests.get(u,headers={"Range":f"bytes={start}-{stop-1}","Accept-Encoding":"identity"},
                      stream=True,auth=lambda r:r,timeout=(8,16),allow_redirects=False) as r:
        span=r.headers.get("Content-Range","")
        if r.status_code!=206 or not span.startswith(f"bytes {start}-{stop-1}/"):
            raise ValueError("Unexpected exact public range "+str(r.status_code))
        b=r.raw.read(stop-start+1)
    if len(b)!=stop-start:
        raise ValueError("Wrong bounded range length")
    return b,dict(url=u,http=206,content_range=span,bytes=len(b),data_class=kind,sha256=sha256(b).hexdigest())


def orbit():
    b,r=read_range(ORBIT,1_014_000,1_146_000)
    records=[]
    for match in re.findall(rb"<OSV>.*?</OSV>",b,re.S):
        x=SOURCE.xml_bytes(match)
        t=SOURCE.sec(x.findtext("UTC"))
        if -70<=t<=70:
            assert x.findtext("Quality")=="NOMINAL" and int(x.findtext("Absolute_Orbit"))==60221
            vals=lambda pref:[float(x.findtext(pref+k)) for k in ("X","Y","Z")]
            records.append((t,vals(""),vals("V")))
    if len(records)<8 or np.any(np.diff([r[0] for r in records])!=10):
        raise ValueError("Missing public Earth-fixed orbit support")
    t,p,v=zip(*records)
    return CubicHermiteSpline(t,p,v,extrapolate=False),r


def packets(g):
    u=ROOT+f"burst_{g}/"
    a,ra=SOURCE.read(u+"echo/zarr.json",4000)
    meta=json.loads(a)
    if meta["shape"]!=[1410,19722] or meta["chunk_grid"]["configuration"]["chunk_shape"]!=[89,2466]:
        raise ValueError("Public array no longer matches full previously validated range")
    b,rb=SOURCE.read(u+"zarr.json?baltic_water_headers=2850000",2850000,prefix=2850000,class_="packet_metadata")
    pp=SOURCE.packets(b,1410)
    h=pp[0]
    t=np.array([p["coarse_time"]-GPS+p["fine_time"] for p in pp])
    codes=np.array([p["azimuth_beam_address"] for p in pp])
    fields=("rank","pri","swst","tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate","swath_number",
            "samples_per_line","range_decimation")
    for i,p in enumerate(pp):
        if (p["pri_count"]!=h["pri_count"]+i or not p["sync_marker_valid"] or p["error_flag"]
                or p["signal_type_name"]!="echo" or any(p[k]!=h[k] for k in fields)):
            raise ValueError("Actual full burst header changed acquisition configuration")
    if not np.isfinite(t).all() or max(abs(np.diff(t)-h["pri"]))>3e-5:
        raise ValueError("Source clock changed known 64 pulse support")
    return h,t,codes,[ra,rb]


def witness(g,h):
    def fetch(j):
        u=ROOT+f"burst_{g}/echo/c/8/{j}"
        b,r=SOURCE.read(u,430000,class_="echo")
        x=ZstdDecompressor().decompress(b,max_output_size=8*89*2466)
        n=len(x)//(8*89)
        if n < min(2466,19722-j*2466) or n>2466:
            raise ValueError("Unsupported edge column size")
        y=np.frombuffer(x,dtype="<c8").reshape(89,n)[:,:min(n,19722-j*2466)]
        return y[TARGET_ROWS.start-8*89:TARGET_ROWS.stop-8*89],r
    with ThreadPoolExecutor(max_workers=6) as pool:
        parsed=list(pool.map(fetch,range(8)))
    iq=np.hstack([x for x,r in parsed])
    if iq.shape!=(64,19722):
        raise ValueError("Full-range witness lost its original width")
    fs=46918402.800000004
    n=round(fs*h["tx_pulse_length"])
    t=np.arange(n)/fs
    f=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(n)
    rc,rd,check=API["SWANSEA"]["compress"](iq,f)
    return dict(shape=list(rc.shape),finite_nonzero_rd=int(np.count_nonzero(rd)),direct_checks=check),[r for x,r in parsed]


def catalog():
    d,r=SOURCE.read(SOURCE.CMR,550000,params={"collection_concept_id":"C2709161906-ASF",
           "temporal":"2025-07-24T05:00:15Z,2025-07-24T05:00:32Z","bounding_box":",".join(map(str,BOUNDS)),
           "page_size":150})
    entries=json.loads(d)["feed"]["entry"]
    second=[]
    output={}
    for g,title in zip(GROUPS,TITLES,strict=True):
        x,=[x for x in entries if x["title"]==title]
        b,r2=SOURCE.read(SOURCE.CMR.replace(".json",".umm_json"),18000,params={"concept_id":x["id"],"page_size":1})
        info,=json.loads(b)["items"]
        values={n["Name"]:n["Values"][0] for n in info["umm"]["AdditionalAttributes"]}
        poly=Polygon(np.fromstring(x["polygons"][0][0],sep=" ").reshape(-1,2)[:,::-1])
        t=SOURCE.sec(values["AZIMUTH_TIME"])
        dt=float(values["AZIMUTH_TIME_INTERVAL"])
        n=int(values["LINES_PER_BURST"])
        first=SOURCE.sec(info["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"])
        output[g]=(poly,dict(concept=x["id"],sensing=first,focused_first=t,focused_mid=t+(n-1)*dt/2))
        second.append(r2)
    return output,[r]+second


def one_grd(label):
    u=GRD+label+"/"
    b,r=SOURCE.read(u+"manifest.safe",30000)
    bind={n.get("role"):n.get("name").rsplit("/",1)[-1].removesuffix(".SAFE")
          for n in SOURCE.xml_bytes(b).findall(".//resource")}
    if (bind["AUX_INS"]!=INS or bind["AUX_CAL"]!=CAL or "060221_077BCD" not in bind["Level-0 Product"]):
        raise ValueError("Actual 5996 production path or auxiliary binding changed")
    d,r2=SOURCE.read(u+"annotation/iw-vv.xml",2150000)
    x=SOURCE.xml_bytes(d)
    if x.findtext(".//attitudeSource")!="Downlink":
        raise ValueError("Unexpected spacecraft attitude origin")
    return x,{k:bind[k] for k in ("AUX_INS","AUX_CAL","Level-0 Product")},[r,r2]


def production():
    with ThreadPoolExecutor(max_workers=5) as pool:
        ao=pool.submit(orbit)
        ag=[pool.submit(one_grd,g) for g in GRDS]
        orbit_model,proof=ao.result()
        p=[k.result() for k in ag]
        successor=pool.submit(ins_successor)
        cal=pool.submit(calibrated)
        ins,ri=successor.result()
        antenna,rc=cal.result()
    all_att=[x for root,_,_ in p for x in root.findall(".//attitudeList/attitude")]
    t=np.array([SOURCE.sec(x.findtext("time")) for x in all_att])
    q=np.array([[float(x.findtext(k)) for k in ("q0","q1","q2","q3")] for x in all_att])
    if p[0][1]["Level-0 Product"]!=RAW or {x.findtext("frame") for x in all_att}!={"GM2000"} or np.any(np.diff(t)<=0):
        raise ValueError("Raw production binding or merged attitude trajectory does not verify")
    f=p[0][0]
    return orbit_model,t,q,float(f.findtext(".//radarFrequency")),antenna,ins,[u for _,u,_ in p], [proof,ri,rc]+sum((rr for _,_,rr in p),[])


def calibrated():
    c=runpy.run_path(str(BASE/"baltic_production_antenna_support"/"study.py"))
    a=c["calibrated_table"]()
    return {int(k):v for k,v in a["intervals_deg"].items()},dict(url=a["url"],http=206,bytes=a["compressed_bytes"],sha256=a["sha256"])


def ins_successor():
    f=runpy.run_path(str(BASE/"baltic_ground_search"/"official_auxiliary.py"))
    b=f["get_archive"]()
    d=f["summarize"](b)
    return d,dict(url=d["public_mpc_endpoint"],http=206,bytes=len(b),sha256=sha256(b).hexdigest())


def geoid():
    header,r=API["geoid_range"](0,16384)
    with tifffile.TiffFile(BytesIO(header)) as ds:
        p=ds.pages[0]
        if (p.tilelength,p.tilewidth,int(p.predictor),int(p.compression))!=(256,256,3,8):
            raise ValueError("Unexpected EGM96 GeoTIFF predictor")
        pos,n=p.dataoffsets[3],p.databytecounts[3]
    body,rr=API["geoid_range"](pos,n)
    a=np.frombuffer(zlib.decompress(body),dtype=np.uint8).reshape(256,1024)
    q=np.cumsum(a,axis=1,dtype=np.uint8).reshape(256,4,256).swapaxes(1,2)
    return np.ascontiguousarray(q).view(">f4").reshape(256,256),[r,rr]


def chart():
    q={"service":"wcs","version":"1.0.0","request":"GetCoverage","coverage":"emodnet:mean",
       "crs":"EPSG:4326","BBOX":",".join(map(str,BOUNDS)),"format":"image/tiff","interpolation":"nearest",
       "resx":".002083334","resy":".002083334"}
    body,r=SOURCE.read(API["BATHY"],2300000,params=q,class_="bathymetry")
    with tifffile.TiffFile(BytesIO(body)) as t:
        p=t.pages[0]
        if p.geotiff_tags["GeographicTypeGeoKey"]!=4326 or p.geotiff_tags["GTRasterTypeGeoKey"]!=1:
            raise ValueError("Wrong official WCS spatial axis")
        return p.asarray(),np.asarray(p.geotiff_tags["ModelTransformation"]),r


def earth_orientation():
    b,r=read_range(EOP,3_608_160,3_610_211)
    result={}
    for line in b.splitlines()[1:-1]:
        day=int(float(line[7:15]))
        if day in (60880,60881):
            result[day]=[float(line[a:z]) for a,z in ((134,144),(144,154),(154,165),(165,175),(175,185))]
    if sorted(result)!=[60880,60881]:
        raise ValueError("Final IERS orbit date rows missing")
    return result,r


def ocn_access():
    url="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    data,r=SOURCE.read(url,12000,params={"$filter":"Name eq '"+OCN+".SAFE'","$select":"Id,Name,ContentLength,ContentDate,S3Path","$top":2})
    item,=json.loads(data)["value"]
    paths={"eopf":EOPF+OCN,"eopf_positive":EOPF+EOPF_POSITIVE,
           "ceda3":"https://dap.ceda.ac.uk/neodc/sentinel1a/data/IW/L2_OCN/IPF_v3/2025/07/24/"+OCN+".zip",
           "ceda4":"https://dap.ceda.ac.uk/neodc/sentinel1a/data/IW/L2_OCN/IPF_v4/2025/07/24/"+OCN+".zip",
           "older_mpc_instrument":"https://obs.eu-nl.otc.t-systems.com/s1ece-archive/s1website/S1A/AUX_INS/2023/12/01/"+INS+".SAFE.zip"}
    out={}
    for name,u in paths.items():
        try:
            with requests.Session() as c:
                c.trust_env=False
                with c.get(u,headers={"Range":"bytes=0-4095","Accept-Encoding":"identity"},
                           auth=lambda r:r,stream=True,allow_redirects=False,timeout=(5,9)) as q:
                    b=q.raw.read(4096)
                    out[name]=dict(url=u,status=q.status_code,bytes=len(b),sha256=sha256(b).hexdigest(),
                                   content_range=q.headers.get("Content-Range"))
        except requests.RequestException as exc:
            out[name]=dict(url=u,status=None,bytes=0,error=type(exc).__name__)
    return dict(official_record=item,paths=out,actual_exact_ocn_RVL_read=False),r


def load_previous(name):
    b=(BASE/"baltic_full64_signal_validation"/name).read_bytes()
    return json.loads(b),sha256(b).hexdigest()


def collect():
    with ThreadPoolExecutor(max_workers=8) as pool:
        raw={g:pool.submit(packets,g) for g in GROUPS}
        job={f.__name__:pool.submit(f) for f in (production,catalog,geoid,chart,earth_orientation,ocn_access)}
        packs={g:f.result() for g,f in raw.items()}
        witnesses={g:pool.submit(witness,g,p[0]) for g,p in packs.items()}
        result={"packets":packs}
        for k,v in job.items():
            result[k]=v.result()
            print("Verified",k,flush=True)
        result["witness"]={g:f.result() for g,f in witnesses.items()}
    return result
