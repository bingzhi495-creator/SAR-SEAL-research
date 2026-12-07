"""Audit the timing and availability of independent public Saltstraumen video and Sentinel-1."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import requests
from shapely.geometry import Point, Polygon

POINT = (14.6187, 67.2317)
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
NBS = "https://nbstds.met.no/thredds/"
NRK = "https://psapi.nrk.no/playback/manifest/program/"
YOUTUBE = "https://www.youtube.com/watch?v="
KYSTR = ("https://xn--vindn-qra.no/webkamera/nordland/bod%C3%B8/"
         "saltstraumen-saltstraumen-bb6953")
CURRENT = "LkcFtSk7g_k"
PREVIOUS = "5SDUaXu1ZzE"
PLAN = "https://sentinels.copernicus.eu/documents/d/sentinel/"
PLANS = (
    "s1c_mp_user_20261204t174625_20261226t201300",
    "s1d_mp_user_20261204t180029_20261224t194200",
)
BURST_FILTERS = {
    "BD4D": ("2026-12-04","16:22:10","16:23:25"),
    "F571": ("2026-12-05","05:44:35","05:45:45"),
    "C959": ("2026-12-06","05:36:30","05:37:40"),
    "1E62": ("2026-12-07","05:28:10","05:29:15"),
}


def fetch(url, maximum, params=None, zip_prefix=False, private_url=False):
    headers={"Accept-Language":"en-US","Accept-Encoding":"identity"}
    if zip_prefix:
        headers["Range"]="bytes=0-511"
    for retry in range(2):
        try:
            with requests.Session() as s:
                s.auth=lambda req:req
                with s.get(url,params=params,headers=headers,timeout=(6,13),stream=True) as r:
                    b=r.raw.read(maximum if zip_prefix else maximum+1,decode_content=True)
                    assert len(b)<=maximum
                    m={"url":r.url if not private_url else urlsplit(r.url).hostname,
                       "http":r.status_code,"bytes":len(b),"sha256":sha256(b).hexdigest()}
                    if r.headers.get("Content-Range"):
                        m["content_range"]=r.headers["Content-Range"]
                    if r.status_code not in (429,502,503,504) or retry==1:
                        return b,m
        except (requests.RequestException,OSError) as e:
            if retry==1:
                raise RuntimeError(f"{type(e).__name__} on {urlsplit(url).hostname}") from None
    raise RuntimeError(urlsplit(url).hostname)


def radar(window):
    start,end,bounds=window
    x,y,u,v=bounds
    p={"$filter":"Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') and "+
       f"ContentDate/Start ge {start}T00:00:00Z and ContentDate/Start lt {end}T00:00:00Z and "+
       f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({x} {y},{u} {y},{u} {v},{x} {v},{x} {y}))')",
       "$select":"Name,Id,ContentDate","$top":100}
    b,m=fetch(CDSE,70_000,p)
    j=json.loads(b)
    assert m["http"]==200 and not j.get("@odata.nextLink")
    return m|{"period_utc":(start,end),"wgs84_box":bounds,
              "products":sorted(j["value"],key=lambda q:q["ContentDate"]["Start"])}


def nrk(part):
    identifier=f"DVST40000{part}15"
    b,m=fetch(NRK+identifier,30_000)
    j=json.loads(b)
    p=j["playable"]
    row=m|{"id":identifier,"status":j["playability"],"duration":p["duration"],
           "published_start":j["availability"]["onDemand"]["from"],
           "geo_blocked":j["availability"]["isGeoBlocked"]}
    assert row["status"]=="playable" and row["geo_blocked"] is False
    if part==1:
        data,meta=fetch(p["assets"][0]["url"],65_000,private_url=True)
        leaf=meta|{"hls_signature":data.startswith(b"#EXTM3U"),
                   "first_display_variant_1280x720_25":
                   b"RESOLUTION=1280x720,FRAME-RATE=25.000" in data}
        row["public_hls_playlist"]=leaf
    return row


def video(video_id):
    b,m=fetch(YOUTUBE+video_id,2_500_000)
    t=b.decode("utf8")
    match=re.search(r"ytInitialPlayerResponse\s*=\s*(\{)",t)
    p,_=json.JSONDecoder().raw_decode(t[match.start(1):])
    clock=p.get("microformat",{}).get("playerMicroformatRenderer",{}).get("liveBroadcastDetails",{})
    meta=p.get("videoDetails",{})
    stream=p.get("streamingData",{})
    return m|{"metadata_clock":clock,"playability":p["playabilityStatus"]["status"],
              "history_capable_flag":bool(re.search(r'"isLiveDvrEnabled":true',t)),
              "stream_descriptors_present":bool(stream),"title":meta.get("title")}


def publisher():
    page,m=fetch(KYSTR,120_000)
    t=page.decode("utf8")
    assert m["http"]==200 and CURRENT in t and "three directions" in t
    return m|{"points_to_current_video":True,"published_switch_directions":["north","south","across"]}


def clock(kv):
    name,(day,a,b)=kv
    p={"collection_concept_id":"C2709161906-ASF","bounding_box":"14.55,67.21,14.66,67.27",
       "temporal":f"{day}T{a}Z,{day}T{b}Z","page_size":28}
    body,m=fetch(CMR,250_000,p)
    records=[]
    for item in json.loads(body)["items"]:
        q=item["umm"]
        polys=q["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        if any(Polygon([(v["Longitude"],v["Latitude"]) for v in poly["Boundary"]["Points"]])
               .covers(Point(POINT)) for poly in polys):
            records.append({"id":item["meta"]["concept-id"],"name":q["GranuleUR"],
                            "span":q["TemporalExtent"]["RangeDateTime"]})
    assert len(records) in (2,4)
    return name,m|{"records":records}


def raw(q):
    name=q["Name"].removesuffix(".SAFE")+".zip"
    d=q["ContentDate"]["Start"][:10].replace("-","/")
    path=f"nbsArchive/{name[:3]}/{d}/IW/"
    data,m=fetch(NBS+"catalog/"+path+"catalog.xml",200_000)
    assert m["http"]==200 and name.encode() in data
    b,meta=fetch(NBS+"fileServer/"+path+name,512,zip_prefix=True)
    return name[-8:-4],{"catalogue":m,"zip":meta|{"valid_header":b.startswith(b"PK\x03\x04")}}


def approx_solar(utc_time):
    """NOAA fractional-year equation of time/declination, without refraction or terrain."""
    t=datetime.fromisoformat(utc_time.replace("Z","+00:00"))
    raw_min=t.hour*60+t.minute+t.second/60
    a=2*math.pi*(t.timetuple().tm_yday-1+(raw_min/60-12)/24)/365
    e=229.18*(0.000075+0.001868*math.cos(a)-0.032077*math.sin(a)
        -0.014615*math.cos(2*a)-0.040849*math.sin(2*a))
    d=0.006918-0.399912*math.cos(a)+0.070257*math.sin(a)-0.006758*math.cos(2*a)       +0.000907*math.sin(2*a)-0.002697*math.cos(3*a)+0.00148*math.sin(3*a)
    h=math.radians((raw_min+e+4*POINT[0])/4-180)
    lat=math.radians(POINT[1])
    return round(math.degrees(math.asin(math.sin(lat)*math.sin(d)+math.cos(lat)*math.cos(d)*math.cos(h))),2)


def plan(label):
    b,m=fetch(PLAN+label,5_000_000)
    recs=[]
    for q in ET.fromstring(b).findall(".//{*}Placemark"):
        r={i.attrib["name"]:i.findtext("{*}value") for i in q.findall("./{*}ExtendedData/{*}Data")}
        if r.get("Mode")!="IW" or not "2026-12-08"<=r["ObservationTimeStart"]<"2026-12-18":
            continue
        for line in q.findall(".//{*}coordinates"):
            coords=[tuple(map(float,x.split(",")[:2])) for x in line.text.split()]
            p=Polygon(coords)
            if p.is_valid and p.covers(Point(POINT)):
                t0,t1=(r[k]+"Z" for k in ("ObservationTimeStart","ObservationTimeStop"))
                recs.append({"platform":r["SatelliteId"],"take":r["DatatakeId"].zfill(6),
                             "begin":t0,"end":t1,"absolute_orbit":r["OrbitAbsolute"],
                             "sun_elevation_endpoints_deg":[approx_solar(t0),approx_solar(t1)]})
                break
    return m|{"planned_intersections":recs}


def run():
    old=("2016-05-07","2016-05-08",(14.54,67.18,14.67,67.30))
    recent=("2026-11-29","2026-12-08",(14.55,67.21,14.66,67.27))
    with ThreadPoolExecutor(10) as p:
        a,z=p.submit(radar,old),p.submit(radar,recent)
        source=p.submit(publisher)
        active=p.submit(video,CURRENT)
        ended=p.submit(video,PREVIOUS)
        section=[p.submit(nrk,i) for i in range(1,7)]
        burst={k:p.submit(clock,(k,v)) for k,v in BURST_FILTERS.items()}
        schedule=[p.submit(plan,k) for k in PLANS]
        old_c,recent_c=a.result(),z.result()
        selected=[q for q in recent_c["products"] if q["Name"].split("_")[-1].split(".")[0]
                  in ("BD4D","C959","1E62")]
        assert len(selected)==3
        prefixes=dict(p.map(raw,selected))
        shots=dict(v.result() for v in burst.values())
        past=[s.result() for s in section]
        active,ended=active.result(),ended.result()
        plans=[f.result() for f in schedule]
        provider=source.result()
    return {"receipt_created_at_utc":datetime.now(timezone.utc).isoformat(),
            "fixed_public_channel_reference":POINT,
            "old_cdse":old_c,"recent_cdse":recent_c,
            "nrk_replay_sections":past,"kystvaer_listing":provider,
            "current_video_metadata_only":active,"previous_video_metadata_only":ended,
            "open_nbs_parents":prefixes,"local_bursts":shots,
            "esa_plans_not_actual_acquisition":plans,
            "new_independently_timestamped_surface_frames":0,
            "new_radar_science_bytes":0,"new_independently_scoreable_area_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("receipt",type=Path)
    cli.parse_args().receipt.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf8")
