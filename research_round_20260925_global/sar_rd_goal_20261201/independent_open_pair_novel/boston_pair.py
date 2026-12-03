"""Verify a new public Boston phase-history/AIS overlap without saving point rows."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import csv
import io
import json
import math
import re
import struct

import requests
import shapely
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform, unary_union
import zstandard


HERE = Path(__file__).resolve().parent
BASE = ("https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/"
        "30e18805-23cc-460e-815c-d5aa47db9dfc/2025-03-15-02-19-51_UMBRA-08/"
        "2025-03-15-02-19-51_UMBRA-08")
AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-03-15.csv.zst"
WATER = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Hydro/MapServer/1/query"
BLOCK = 2 * 1024**2
AIS_CAP = 28 * 1024**2
SIG = 128


def session():
    client = requests.Session()
    client.trust_env = False
    return client


def get(url, limit, params=None):
    with session() as client:
        with client.get(url, params=params, headers={"Accept-Encoding":"identity"},
                        timeout=(8, 15), stream=True, allow_redirects=False) as reply:
            reply.raise_for_status()
            raw = reply.raw.read(limit + 1)
    if len(raw)>limit:
        raise ValueError("Metadata resource larger than authorized cap")
    return raw


def ranged_once(client, url, off, size, known_tag=None):
    span = f"{off}-{off + size - 1}"
    headers = {"Accept-Encoding":"identity","Range":f"bytes={span}","Connection":"close"}
    if known_tag:
        headers["If-Match"] = known_tag
    with client.get(url, params={"range_key":span}, headers=headers, timeout=(8, 12),
                    stream=True, allow_redirects=False) as reply:
        reply.raise_for_status()
        content_range=reply.headers.get("Content-Range","")
        tag=reply.headers.get("ETag")
        if reply.status_code!=206 or not content_range.startswith(f"bytes {span}/"):
            raise ValueError("Expected validated HTTP 206")
        if known_tag and known_tag!=tag:
            raise ValueError("ETag changed between bounded ranges")
        raw=reply.raw.read(size + 1)
        available=int(content_range.split("/")[-1])
    if len(raw)!=size:
        raise ValueError("Range body not exactly the requested size")
    return raw, available, tag


def ranged(client, url, off, size, known_tag=None):
    attempts = (url, url.replace("https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/",
                                 "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/"))
    for endpoint in attempts:
        try:
            return ranged_once(client, endpoint, off, size, known_tag)
        except (requests.ConnectionError, requests.Timeout, OSError) as failure:
            last_failure = failure
    raise last_failure


def parse_xml(data):
    root=ET.fromstring(data)
    for node in root.iter():
        node.tag=node.tag.rsplit("}", 1)[-1]
    return root


def outline(root, xpath):
    points=[(float(p.findtext("Lon")),float(p.findtext("Lat"))) for p in root.find(xpath)]
    polygon=Polygon(points)
    if len(points)!=4 or not polygon.is_valid:
        raise ValueError("Raster outline is invalid")
    return polygon


def projected_area(shape_xy, lat, lon):
    meters_per_lat=111132.954
    meters_per_lon=111319.491*math.cos(math.radians(lat))
    scaled=transform(lambda x,y:((x-lon)*meters_per_lon,(y-lat)*meters_per_lat),shape_xy)
    return scaled.area / 1_000_000


def mapped_water(geometry):
    params=dict(f="geojson",where="1=1",geometryType="esriGeometryEnvelope",inSR=4326,outSR=4326,
                spatialRel="esriSpatialRelIntersects",outFields="MTFCC",
                geometry=",".join(f"{v:.9f}" for v in geometry.bounds),
                returnGeometry="true",geometryPrecision=6,maxAllowableOffset=.00003)
    raw=get(WATER,800_000,params)
    doc=json.loads(raw)
    if doc.get("type")!="FeatureCollection" or not doc["features"] or doc.get("exceededTransferLimit"):
        raise ValueError("No complete Census hydrographic features")
    shapes=[shapely.make_valid(shape(f["geometry"])) for f in doc["features"]]
    polygon=unary_union(shapes).intersection(geometry)
    return polygon,dict(url=WATER,output_features=len(shapes),body_bytes=len(raw),sha256=sha256(raw).hexdigest())


def radar_identity(base=BASE):
    cphd = base + "_CPHD.cphd"
    sicd = base + "_SICD.nitf"
    stac = base + ".stac.v2.json"
    doc=json.loads(get(stac,96_000))
    geo=shapely.force_2d(shape(doc["geometry"]))
    if not geo.is_valid:
        raise ValueError("Invalid official nominal outline")
    with session() as client:
        h,n,tag=ranged(client,cphd,0,1024)
        txt=h.split(b"\x0c\n",1)[0].decode("ascii")
        if not txt.startswith("CPHD/"):
            raise ValueError("CPHD header missing")
        fields=dict(line.split(" := ",1) for line in txt.splitlines() if " := " in line)
        xml_len=int(fields["XML_BLOCK_SIZE"])
        if xml_len>192_000:
            raise ValueError("CPHD XML larger than metadata cap")
        x=parse_xml(ranged(client,cphd,int(fields["XML_BLOCK_BYTE_OFFSET"]),xml_len,tag)[0])
        area=outline(x,"SceneCoordinates/ImageAreaCornerPoints")
        data=x.find("Data")
        channel,=data.findall("Channel")
        nv,nc=[int(channel.findtext(f)) for f in ("NumVectors","NumSamples")]
        stride=int(data.findtext("NumBytesPVP"))
        first_byte=int(fields["PVP_BLOCK_BYTE_OFFSET"])+int(channel.findtext("PVPArrayByteOffset"))
        time_field=x.find("PVP/TxTime")
        assert time_field.findtext("Format")=="F8"
        offset=8*int(time_field.findtext("Offset"))
        secs=[]
        for ix in (0,nv//2,nv-1):
            pvp=ranged(client,cphd,first_byte+stride*ix,stride,tag)[0]
            secs.append(struct.unpack_from(">d",pvp,offset)[0])
        assert secs[0]<secs[1]<secs[2]
        native_domain=x.findtext("Global/DomainType")
        native_format=data.findtext("SignalArrayFormat")
        assert native_domain=="FX" and native_format=="CF8"
        signal_off=(int(fields["SIGNAL_BLOCK_BYTE_OFFSET"])+int(channel.findtext("SignalArrayByteOffset"))
                    +8*(nv//2*nc+nc//2))
        values=ranged(client,cphd,signal_off,8*SIG,tag)[0]
        iq=list(struct.iter_unpack(">ff", values))
        assert len(iq)==SIG and all(math.isfinite(z) for a in iq for z in a)
        assert any(a!=0 or b!=0 for a,b in iq)
        sf,nt,stag=ranged(client,sicd,0,2048)
        assert sf.startswith(b"NITF02.10")
        tail=ranged(client,sicd,nt-262144,262144,stag)[0]
    clip=re.search(rb"<SICD\b.*?</SICD>",tail,re.S)
    if not clip:
        raise ValueError("SICD XML not found in bounded file tail")
    focus=parse_xml(clip.group(0))
    start=x.findtext("Global/Timeline/CollectionStart")
    name=x.findtext("CollectionID/CoreName")
    if (name,start)!=(focus.findtext("CollectionInfo/CoreName"),focus.findtext("Timeline/CollectStart")):
        raise ValueError("SICD and CPHD metadata disagree")
    fc=outline(focus,"GeoData/ImageCorners")
    common=area.intersection(fc).intersection(geo)
    assert common.is_valid and not common.is_empty
    lat,lon=common.centroid.y,common.centroid.x
    date=datetime.fromisoformat(start.replace("Z","+00:00"))
    times=[date+timedelta(seconds=t) for t in secs]
    record=dict(source=stac,cphd=cphd,sicd=sicd,core_name=name,format=native_format,domain=native_domain,
                cphd_total_bytes=n,sicd_total_bytes=nt,start_utc=start,samples_per_pulse=nc,vectors=nv,
                tx_ref_times_s=secs,tx_ref_times_utc=[q.isoformat() for q in times],polarization=doc["properties"]["sar:polarizations"],
                nonzero_finite_iq_samples=sum(a!=0 or b!=0 for a,b in iq),
                geometry_area_km2={k:projected_area(g,lat,lon) for k,g in (("cphd",area),("sicd",fc),("stac",geo),("three_way_common",common))},
                bounded_science_bytes=SIG*8)
    return common,(times[0],times[-1]),record


def read_ais(common, interval, replay_early_receipt=False):
    a,b=interval
    mid=a+(b-a)/2
    lo=(mid-timedelta(seconds=180)).isoformat()[:19].replace("T"," ")
    hi=(mid+timedelta(seconds=180)).isoformat()[:19].replace("T"," ")
    x0,y0,x1,y1=common.buffer(.018).bounds
    codec=zstandard.ZstdDecompressor().decompressobj()
    source=sha256()
    first=""
    last=""
    pending=b""
    columns=None
    tracks=defaultdict(set)
    counts=Counter()
    used=0
    duration=[]
    def worker(start,tag):
        for _ in range(2):
            try:
                with session() as client:
                    return ranged(client,AIS,start,BLOCK,tag)
            except (requests.RequestException,OSError):
                continue
        return None
    with ThreadPoolExecutor(5) as pool:
        jobs={0:pool.submit(worker,0,None)}
        exhausted=False
        tag=None
        for off in range(0,AIS_CAP,BLOCK):
            if off not in jobs:
                break
            result=jobs.pop(off).result()
            if result is None:
                break
            raw,size,new_tag=result
            if tag is None:
                tag=new_tag
                for nxt in range(BLOCK,min(AIS_CAP,6*BLOCK),BLOCK):
                    jobs[nxt]=pool.submit(worker,nxt,tag)
            elif new_tag!=tag:
                raise ValueError("NOAA public object identity changed")
            nxt=off+5*BLOCK
            if nxt<AIS_CAP and nxt not in jobs:
                jobs[nxt]=pool.submit(worker,nxt,tag)
            source.update(raw)
            used+=len(raw)
            decoded=pending+codec.decompress(raw)
            if b"\n" not in decoded:
                pending=decoded
                continue
            lines,pending=decoded.rsplit(b"\n",1)
            reader=csv.reader(io.StringIO(lines.decode("utf-8-sig")))
            if columns is None:
                columns=next(reader)
                wanted=("mmsi","base_date_time","longitude","latitude","vessel_type","sog")
                aliases={"base_date_time":"basedatetime","longitude":"lon","latitude":"lat","vessel_type":"vesseltype"}
                cols=[val.lower() for val in columns]
                idx=[cols.index(val if val in cols else aliases[val]) for val in wanted]
            minimum=None
            for row in reader:
                if len(row)!=len(columns):
                    counts["malformed_rows"]+=1
                    continue
                counts["parsed_rows"]+=1
                text=row[idx[1]].replace("T"," ")[:19]
                if not first or text<first:
                    first=text
                if text>last:
                    last=text
                minimum=text if minimum is None else min(text,minimum)
                if not lo<=text<=hi:
                    continue
                counts["national_rows_in_window"]+=1
                try:
                    lon,lat=float(row[idx[2]]),float(row[idx[3]])
                except (TypeError,ValueError):
                    continue
                if not (x0<=lon<=x1 and y0<=lat<=y1):
                    continue
                counts["padded_outline_window_rows"]+=1
                try:
                    code=int(float(row[idx[4]]))
                    rate=float(row[idx[5]])
                except (TypeError,ValueError,OverflowError):
                    code=-1
                    rate=0
                when=datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()
                tracks[row[idx[0]]].add((when,lon,lat,code,rate))
            duration.append((off,minimum,last))
            margin=(mid+timedelta(minutes=12)).isoformat()[:19].replace("T"," ")
            if replay_early_receipt:
                reached=(last>=margin)
            else:
                reached=(counts["national_rows_in_window"]>0 and minimum is not None and minimum>=margin)
            if reached:
                exhausted=True
                break
        unused_cancelled=sum(job.cancel() for job in jobs.values())
    return tracks,dict(source=AIS,object_bytes=size if used else None,etag=tag,
                      contiguous_bytes=used,validated_prefix_sha256=source.hexdigest(),
                      coverage_utc=[first,last],counts=dict(counts),cap=AIS_CAP,
                      stopped_after_time_margin=exhausted,unused_pending_cancelled=unused_cancelled,
                      full_order_or_crc_verified=False)


def aggregate(tracks, outline, water, dt):
    a,b=map(datetime.timestamp,dt)
    mid=(a+b)/2
    roles=("direct","near30","bracket30","bracket60","bracket120")
    totals={r:{"all":0,"civil":0,"civil_speed_ge_1kn":0,"civil_water":0,"civil_water_speed_ge_1kn":0} for r in (*roles,"tight_union")}
    for packet in tracks.values():
        rows=sorted(packet)
        times={x[0] for x in rows}
        if len(times)!=len(rows):
            continue
        known={x[3] for x in rows}
        civil=len(known)==1 and next(iter(known)) in (30,31,32,52,*range(60,90))
        direct=[r for r in rows if a<=r[0]<=b and outline.covers(Point(r[1:3]))]
        close=[r for r in rows if abs(r[0]-mid)<=30 and outline.covers(Point(r[1:3]))]
        candidates={}
        for role,group in (("direct",direct),("near30",close)):
            if group:
                best=min(group,key=lambda r:abs(r[0]-mid))
                candidates[role]=(Point(best[1:3]),best[-1]>=1)
        before=[r for r in rows if r[0]<=mid]
        after=[r for r in rows if r[0]>mid]
        if before and after:
            l,r=before[-1],after[0]
            gap=max(mid-l[0],r[0]-mid)
            q=(mid-l[0])/(r[0]-l[0])
            pt=Point(l[1]+q*(r[1]-l[1]),l[2]+q*(r[2]-l[2]))
            if outline.covers(pt):
                for limit in (30,60,120):
                    if gap<=limit:
                        candidates[f"bracket{limit}"]=(pt,min(l[-1],r[-1])>=1)
        for role,(pt,moving) in candidates.items():
            counts=totals[role]
            wet=water is not None and water.covers(pt)
            counts["all"]+=1
            counts["civil"]+=int(civil)
            counts["civil_speed_ge_1kn"]+=int(civil and moving)
            counts["civil_water"]+=int(civil and wet)
            counts["civil_water_speed_ge_1kn"]+=int(civil and wet and moving)
        tight=[candidates[key] for key in ("direct","near30","bracket60") if key in candidates]
        if tight:
            counts=totals["tight_union"]
            counts["all"]+=1
            counts["civil"]+=int(civil)
            counts["civil_speed_ge_1kn"]+=int(civil and any(moving for _,moving in tight))
            counts["civil_water"]+=int(civil and water is not None and any(water.covers(pt) for pt,_ in tight))
            counts["civil_water_speed_ge_1kn"]+=int(civil and water is not None and any(moving and water.covers(pt) for pt,moving in tight))
    if water is None:
        for row in totals.values():
            row["civil_water"]=None
            row["civil_water_speed_ge_1kn"]=None
    return totals


def run(replay_early_receipt=False):
    common,interval,radar=radar_identity()
    print(json.dumps(radar),flush=True)
    with ThreadPoolExecutor(2) as pool:
        aw=pool.submit(mapped_water,common)
        at=pool.submit(read_ais,common,interval,replay_early_receipt)
        try:
            water,wr=aw.result()
            wr["common_charted_water_km2"]=projected_area(water,common.centroid.y,common.centroid.x)
        except (ValueError,OSError,requests.RequestException) as exc:
            water=None
            wr={"kind":type(exc).__name__,"common_charted_water_km2":None}
        tracks,ref=at.result()
    totals=aggregate(tracks,common,water,interval)
    result=dict(radar=radar,water=wr,ais=ref,aggregate_references=totals,
                qualifying_modeled_rd_area_km2=None,formal_scoring=False,transmitted_rows_saved=0,identifiers_saved=0)
    with (HERE/"boston_pair.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2,sort_keys=True)
        file.write("\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    from argparse import ArgumentParser

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--replay-early-receipt",action="store_true")
    run(parser.parse_args().replay_early_receipt)

