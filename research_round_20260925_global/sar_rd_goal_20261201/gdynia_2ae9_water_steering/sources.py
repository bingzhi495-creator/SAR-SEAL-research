"""Bounded public Gdynia 2AE9 inputs for native ocean geometry."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
import csv
import json
import runpy
import zlib

import numpy as np
import requests
import tifffile
from shapely.geometry import Polygon
from zstandard import ZstdDecompressor

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
T=runpy.run_path(str(ROOT/"gdansk_gdynia_2ae9_transfer"/"measure.py"))
PARENT=runpy.run_path(str(ROOT/"gdansk_gdynia_native_geometry"/"measure.py"))
API=runpy.run_path(str(ROOT/"swansea_iw2_water_support"/"sources.py"))
GEO=API["GEO"]
SOURCE=PARENT["sources"]
SOURCE.EPOCH,SOURCE.ORBIT_FILE,SOURCE.ORBIT=T["EPOCH"],T["ORBIT_FILE"],T["ORBIT"]
GPS=(SOURCE.EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
B=(-5.,0.,5.)
GROUP=32
TARGET_ROWS=slice(554,618)
COLS=(10,11,12,13,14,15)
BOUNDS=(17.37,54.29,18.79,54.68)
PACKET_COUNT=1409
ROOT_URL=T["BASE"]+"burst_32/"
CONCEPT=T["GROUPS"][32][0]
EOP="https://maia.usno.navy.mil/ser7/finals2000A.all"


def load_previous(name):
    b=(ROOT/"gdansk_gdynia_2ae9_transfer"/name).read_bytes()
    return json.loads(b),sha256(b).hexdigest()


def packet_headers():
    b,r=SOURCE.read(ROOT_URL+"zarr.json?gdynia_water_prefix=2760000",2760000,prefix=2760000,class_="packet_metadata")
    pp=SOURCE.packets(b,PACKET_COUNT)
    h=pp[0]
    keys=("pri","rank","swst","tx_pulse_length","tx_ramp_rate","tx_pulse_start_freq","swath_number",
          "range_decimation","samples_per_line","instrument_configuration_id","elevation_beam_address")
    if not all(all(q[k]==h[k] for k in keys) and q["signal_type_name"]=="echo" and q["sync_marker_valid"]
               and not q["ssb_flag"] and not q["error_flag"] for q in pp):
        raise ValueError("Unexpected changing configuration or invalid group packet")
    counts=[q["pri_count"]-h["pri_count"] for q in pp]
    t=np.array([q["coarse_time"]-GPS+q["fine_time"] for q in pp])
    beam=np.array([q["azimuth_beam_address"] for q in pp])
    if counts!=list(range(PACKET_COUNT)) or max(abs(np.diff(t)-h["pri"]))>1/65536:
        raise ValueError("Time steps or pulse order changed")
    return h,t,beam,r


def echo():
    a,r=SOURCE.read(ROOT_URL+"echo/zarr.json",3000)
    js=json.loads(a)
    if js["shape"]!=[PACKET_COUNT,23808] or js["data_type"]!="complex64":
        raise ValueError("Unexpected public waveform array")
    height,width=js["chunk_grid"]["configuration"]["chunk_shape"]
    if (height,width)!=(89,1488):
        raise ValueError("Unexpected public waveform chunk shape")
    row=TARGET_ROWS.start//height
    if row!=(TARGET_ROWS.stop-1)//height:
        raise ValueError("Fixed 64-pulse aperture needs multiple tile rows")
    old,_=load_previous("receipt.json")
    oldsha={q["url"]:q["sha256"] for v in old["real_windows"] if v["group"]==GROUP for q in v["echo_receipts"]}
    def tile(j):
        addr=ROOT_URL+f"echo/c/{row}/{j}"
        payload,receipt=SOURCE.read(addr,375000,class_="echo")
        if addr in oldsha and receipt["sha256"]!=oldsha[addr]:
            raise ValueError("Waveform differs from prior common bytes")
        arr=np.frombuffer(ZstdDecompressor().decompress(payload,max_output_size=height*width*8),dtype="<c8")
        region=arr.reshape(height,width)[TARGET_ROWS.start-row*height:TARGET_ROWS.stop-row*height]
        return region,receipt
    with ThreadPoolExecutor(max_workers=5) as pool:
        reads=list(pool.map(tile,COLS))
    return np.hstack([x for x,_ in reads]),width*COLS[0],[r]+[q for _,q in reads]


def official_production():
    grid=SOURCE.orbit
    with ThreadPoolExecutor(max_workers=5) as pool:
        a=pool.submit(SOURCE.open_aux,("AUX_INS",PARENT["AUX"]["AUX_INS"]))
        b=pool.submit(SOURCE.open_aux,("AUX_CAL",PARENT["AUX"]["AUX_CAL"]))
        o=pool.submit(grid)
        groups={k:pool.submit(grd,k) for k in T["LABELS"]}
        _,ins,ar=a.result()
        _,cal,br=b.result()
        orbit,opr=o.result()
        a0,a1=[f.result() for f in groups.values()]
    iw,=[q for q in ins.iter("swathParams") if q.findtext("swath")=="IW1"]
    internal,=[q for q in ins.iter("internalCalibrationParams") if q.findtext("swath")=="IW1" and q.findtext("polarisation")=="VV"]
    gain,=[q.find("azimuthAntennaPattern") for q in cal.iter("calibrationParams")
           if q.findtext("swath")=="IW1" and q.findtext("polarisation")=="VV"]
    z=np.fromstring(gain.findtext("values"),sep=" ")
    a=(np.arange(len(z))-len(z)//2)*float(gain.findtext("azimuthAngleIncrement"))
    passes={d:GEO.crossings(a,z,d) for d in (3,6)}
    source=dict(orbit=orbit,grd=a1[0],carrier=float(a0[0].findtext(".//radarFrequency")),sweep=float(iw.findtext("radarParams/azimuthSteeringRate")))
    replica,=[q.find("referenceReplica") for q in a0[0].findall(".//replicaInformation") if q.findtext("swath")=="IW1"]
    source["delay"]=float(ins.findtext(".//deltaTSuppr"))-float(internal.findtext("swstBias"))-float(replica.findtext("timeDelay"))
    points=[q for anno,_,_ in (a0,a1) for q in anno.findall(".//attitudeList/attitude")]
    dates=np.array([SOURCE.sec(q.findtext("time")) for q in points])
    quat=np.array([[float(q.findtext("q"+str(i))) for i in range(4)] for q in points])
    if not np.all(np.diff(dates)>0) or {q.findtext("frame") for q in points}!={"GM2000"}:
        raise ValueError("GRD downlink attitude does not join ordered frames")
    return source,passes,dates,quat,[x[1] for x in (a0,a1)],[opr,ar,br]+a0[2]+a1[2]


def grd(tag):
    name=T["GRD"]+T["LABELS"][tag]+"/"
    manifest,rm=SOURCE.read(name+"manifest.safe",28000)
    lineage={x.get("role"):x.get("name").rsplit("/",1)[-1] for x in SOURCE.xml_bytes(manifest).findall(".//resource")}
    if lineage["Level-0 Product"]!={"3C91":T["RAW"],"5613":T["ADJACENT_RAW"]}[tag]:
        raise ValueError("Wrong orbit slice production ancestry")
    for k in ("AUX_INS","AUX_CAL"):
        if lineage[k]!=PARENT["AUX"][k][0]+".SAFE":
            raise ValueError("Official auxiliary identity is inconsistent")
    note,rn=SOURCE.read(name+"annotation/iw-vv.xml",1_900_000)
    root=SOURCE.xml_bytes(note)
    head=root.find("adsHeader")
    if tuple(head.findtext(k) for k in ("missionId","absoluteOrbitNumber","missionDataTakeId","polarisation")) != ("S1A","57049","459497","VV"):
        raise ValueError("Wrong same-datatake VV measurement")
    if root.findtext(".//attitudeSource")!="Downlink":
        raise ValueError("Wrong production attitude origin")
    return root,{"product":tag,"raw_lineage":lineage["Level-0 Product"],"cal":lineage["AUX_CAL"],"ins":lineage["AUX_INS"]},[rm,rn]


def chart():
    q={"service":"wcs","version":"1.0.0","request":"GetCoverage","coverage":"emodnet:mean","crs":"EPSG:4326",
       "BBOX":",".join(map(str,BOUNDS)),"format":"image/tiff","interpolation":"nearest",
       "resx":".001041667","resy":".001041667"}
    b,r=SOURCE.read(API["BATHY"],4_060_000,params=q,class_="bathymetry")
    with tifffile.TiffFile(BytesIO(b)) as ds:
        p=ds.pages[0]
        tr=np.array(p.geotiff_tags["ModelTransformation"])
        z=p.asarray()
        if p.geotiff_tags["GeographicTypeGeoKey"]!=4326 or p.geotiff_tags["GTRasterTypeGeoKey"]!=1 or z.dtype!=np.float32:
            raise ValueError("Unexpected depth coordinate or numeric format")
    return z,tr,r


def geoid():
    b,r=API["geoid_range"](0,16_384)
    with tifffile.TiffFile(BytesIO(b)) as ds:
        p=ds.pages[0]
        assert (p.tilelength,p.tilewidth,int(p.predictor),int(p.compression))==(256,256,3,8)
        pos,n=p.dataoffsets[3],p.databytecounts[3]
    body,r2=API["geoid_range"](pos,n)
    a=np.frombuffer(zlib.decompress(body),dtype=np.uint8).reshape(256,1024)
    q=np.cumsum(a,axis=1,dtype=np.uint8).reshape(256,4,256).swapaxes(1,2)
    return np.ascontiguousarray(q).view(">f4").reshape(256,256),[r,r2]


def height(z,lon,lat):
    x,y=(lon+180)/.25-768,(90-lat)/.25
    i,j=np.floor(x).astype(int),np.floor(y).astype(int)
    if min(i.min(),j.min())<0 or max(i.max(),j.max())>=255:
        raise ValueError("Unexpected Gdynia geoid interpolation extent")
    a,b=x-i,y-j
    return (1-b)*((1-a)*z[j,i]+a*z[j,i+1])+b*((1-a)*z[j+1,i]+a*z[j+1,i+1])


def eop():
    start,end=3_566_800,3_568_900
    h={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
    with requests.get(EOP,headers=h,auth=lambda r:r,stream=True,timeout=(7,12)) as r:
        span=r.headers.get("Content-Range","")
        if r.status_code!=206 or not span.startswith(f"bytes {start}-{end}/"):
            raise ValueError("EOP response does not cover required interval")
        b=r.raw.read(end-start+2)
    if len(b)!=end-start+1:
        raise ValueError("Unexpected EOP response length")
    rows={}
    for l in b.splitlines()[1:-1]:
        d=int(float(l[7:15]))
        if d in (60662,60663):
            rows[d]=[float(l[a:z]) for a,z in ((134,144),(144,154),(154,165),(165,175),(175,185))]
    if sorted(rows)!=[60662,60663]:
        raise ValueError("Missing final dates around Gdynia")
    return rows,dict(url=EOP,http=206,content_range=span,bytes=len(b),sha256=sha256(b).hexdigest())


def catalogue():
    q={"concept_id":CONCEPT,"page_size":1}
    a,ra=SOURCE.read(SOURCE.CMR,12000,params=q)
    b,rb=SOURCE.read(SOURCE.CMR.replace(".json",".umm_json"),19000,params=q)
    row,=json.loads(a)["feed"]["entry"]
    umm,=json.loads(b)["items"]
    node=umm["umm"]
    vals={row["Name"]:row["Values"][0] for row in node["AdditionalAttributes"]}
    poly=Polygon(np.fromstring(row["polygons"][0][0],sep=" ").reshape(-1,2)[:,::-1])
    if row["id"]!=CONCEPT or umm["meta"]["concept-id"]!=CONCEPT or "_IW1_" not in row["title"] or not poly.is_valid:
        raise ValueError("Unexpected Gdynia candidate geography")
    time=node["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"]
    zero=SOURCE.sec(vals["AZIMUTH_TIME"])
    middle=zero+(int(vals["LINES_PER_BURST"])-1)*float(vals["AZIMUTH_TIME_INTERVAL"])/2
    return poly,dict(concept=CONCEPT,title=row["title"],start=time,first=zero,mid=middle),[ra,rb]


def tide():
    fields="station_name,station_code,agency_id,time,sea_level,flag1,flag2"
    q=fields+"&latitude>=54.45&latitude<=54.60&longitude>=18.48&longitude<=18.68"
    q+="&time>=2024-12-18T15:00:00Z&time<=2024-12-18T18:00:00Z"
    url=API["TIDE"]+"?"+quote(q,safe=",&")
    try:
        data,r=SOURCE.read(url,25000,class_="independent_tide")
    except (RuntimeError,ValueError) as ex:
        return dict(available=False,diagnostic=str(ex)),[]
    rows=list(csv.DictReader(data.decode().splitlines()))
    records=[x for x in rows if x["flag1"]=="1" and x["flag2"]=="1" and str(x["time"]).endswith("Z")]
    return dict(available=bool(records),quality_accepted=records,datum_not_transferred=True),[r]


def collect():
    fn=(packet_headers,echo,official_production,chart,geoid,eop,catalogue,tide)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(f) for f in fn]
        output=[]
        for f,j in zip(fn,jobs,strict=True):
            output.append(j.result())
            print("Public source verified",f.__name__,flush=True)
    return output
