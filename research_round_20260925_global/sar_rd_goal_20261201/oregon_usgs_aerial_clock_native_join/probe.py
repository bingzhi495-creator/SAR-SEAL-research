"""Verify published USGS Oregon aerial picture clocks against the nearest Sentinel native take."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from bs4 import BeautifulSoup
from PIL import Image
import requests
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

USGS = "https://cmgds.marine.usgs.gov/"
ARCHIVE = USGS+"data-services/rscc/pcmsc_planecam/OR_coastal_20260503/"
META = USGS+"catalog/pcmsc/DataServices/rscc/pcmsc_planecam/OR_coastal_20260503_metadata.html"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
NBS = "https://nbstds.met.no/thredds/catalog/nbsArchive/S1D/2026/05/04/IW/catalog.xml"
BOX = (-125.0,43.85,-123.4,46.4)
RING = "-125.0 43.85,-123.4 43.85,-123.4 46.4,-125.0 46.4,-125.0 43.85"
LANDMARKS = {"Columbia_mouth":(-124.025,46.237),"Astoria":(-123.832,46.195),
             "Tillamook":(-123.949,45.564),"Yaquina":(-124.061,44.608)}
IMAGE_PATTERN = re.compile(r"CAM\d{3}_(\d{14})_(\d\d)")


def fetch(url,limit,params=None,prefix=None):
    headers={"Accept-Encoding":"identity"}
    if prefix:
        headers["Range"]=f"bytes=0-{prefix-1}"
    for attempt in range(2):
        try:
            with requests.Session() as s:
                s.auth=lambda req:req
                with s.get(url,params=params,headers=headers,timeout=(6,12),
                           stream=True,allow_redirects=False) as r:
                    b=r.raw.read(prefix if prefix else limit+1,decode_content=True)
                    assert len(b)<=limit
                    meta={"url":r.url,"http":r.status_code,"bytes":len(b),"sha256":sha256(b).hexdigest()}
                    redirect=r.headers.get("Location")
                    if redirect:
                        meta["redirect_host"]=urlsplit(redirect).hostname
                    if r.headers.get("Content-Range"):
                        meta["content_range"]=r.headers["Content-Range"]
                    if r.headers.get("CMR-Hits"):
                        meta["cmr_hits"]=int(r.headers["CMR-Hits"])
                    if r.status_code not in (429,502,503,504) or attempt==1:
                        return b,meta,redirect
        except (OSError,requests.RequestException) as e:
            if attempt==1:
                raise RuntimeError(f"{type(e).__name__} from {urlsplit(url).hostname}") from None


def dt(s):
    return datetime.fromisoformat(s.replace("Z","+00:00"))


def local(s):
    major,centis=IMAGE_PATTERN.fullmatch(s).groups()
    return datetime.strptime(major,"%Y%m%d%H%M%S")+timedelta(milliseconds=10*int(centis))


def usgs_archive():
    b,m,_=fetch(ARCHIVE+"jpg_adobe/",950_000)
    assert m["http"]==200
    jpg=sorted({x.removesuffix(".jpg") for el in BeautifulSoup(b,"html.parser").find_all("a",href=True)
                if (x:=el["href"]).endswith(".jpg") and IMAGE_PATTERN.fullmatch(x.removesuffix(".jpg"))})
    assert len(jpg)==3930
    data,geo,_=fetch(ARCHIVE+"finding_aids/OR_coastal_20260503.kmz",100_000)
    with ZipFile(BytesIO(data)) as z:
        child,=z.infolist()
        assert child.file_size<=3_500_000
        root=ET.fromstring(z.read(child))
    index={q.findtext("{*}name"):Point(tuple(map(float,q.findtext(".//{*}coordinates").split(",")[:2])))
              for q in root.findall(".//{*}Placemark")}
    assert set(index)==set(jpg)
    geo|={"camera_center_points":len(root.findall(".//{*}Point")),
          "image_footprint_polygons":len(root.findall(".//{*}Polygon")),
          "KML_TimeStamp_elements":len(root.findall(".//{*}TimeStamp"))}
    assert geo["camera_center_points"]==3930 and geo["image_footprint_polygons"]==0
    return {"file_index":m|{"jpeg_count":len(jpg),"first":jpg[0],"last":jpg[-1]},"finding_aid":geo},index


def usgs_metadata():
    b,m,_=fetch(META,80_000)
    t=" ".join(BeautifulSoup(b,"html.parser").stripped_strings)
    assert "time data are accurate to within a few minutes" in t and "switched to PST" in t
    return m|{"camera_clock_documented_PST":True,"camera_UTC_accuracy_order":"minutes",
              "typical_standalone_position_m":200}


def jpeg_header(name):
    b,m,_=fetch(ARCHIVE+"jpg_adobe/"+name+".jpg",65_536,prefix=65_536)
    assert m["http"]==206 and b.startswith(b"\xff\xd8")
    img=Image.open(BytesIO(b))
    exif=img.getexif()
    ex,gps=exif.get_ifd(34665),exif.get_ifd(34853)
    camera_clock=datetime.strptime(ex[36867],"%Y:%m:%d %H:%M:%S")+timedelta(
        milliseconds=10*int(ex[37521]))
    assert camera_clock==local(name)
    d0=datetime.strptime(gps[29],"%Y:%m:%d").replace(tzinfo=timezone.utc)
    h,minute,sec=map(float,gps[7])
    gps_clock=d0+timedelta(hours=h,minutes=minute,seconds=sec)
    residual=((camera_clock+timedelta(hours=8)).replace(tzinfo=timezone.utc)-gps_clock).total_seconds()
    return m|{"file_stem":name,"dimensions":img.size,"EXIF_camera_local_clock":camera_clock.isoformat(),
              "EXIF_GPS_UTC":gps_clock.isoformat(),"PST_converted_local_minus_GPS_s":residual}


def survey_catalogue():
    p={"$filter":"Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') and "+
       "ContentDate/Start ge 2026-05-03T00:00:00Z and ContentDate/Start lt 2026-05-05T00:00:00Z and "+
       f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({RING}))')",
       "$select":"Name,Id,ContentDate,GeoFootprint","$top":100}
    b,m,_=fetch(CDSE,100_000,p)
    j=json.loads(b)
    assert m["http"]==200 and not j.get("@odata.nextLink")
    assert len(j["value"])==3 and all("_004629_" in q["Name"] for q in j["value"])
    rows=sorted(j["value"],key=lambda x:x["ContentDate"]["Start"])
    return m,rows


def bursts():
    p={"collection_concept_id":"C2709161906-ASF","bounding_box":"-125,43.85,-123.4,46.4",
       "temporal":"2026-05-03T00:00:00Z,2026-05-04T23:59:00Z","page_size":80}
    b,m,_=fetch(CMR,200_000,p)
    blocks=[]
    for it in json.loads(b)["items"]:
        q=it["umm"]
        polys=q["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        geo=[Polygon([(v["Longitude"],v["Latitude"]) for v in poly["Boundary"]["Points"]]) for poly in polys]
        i={"id":it["meta"]["concept-id"],"name":q["GranuleUR"],"date":q["TemporalExtent"]["RangeDateTime"]}
        blocks.append((i,geo))
    assert len(blocks)==m["cmr_hits"]==30
    return m,blocks


def near_station(camera_points,blocks):
    result={}
    for k,(x,y) in LANDMARKS.items():
        anchor=Point(x,y)
        d=[111200*math.hypot((p.x-x)*math.cos(math.radians(y)),p.y-y) for p in camera_points.values()]
        result[k]={"representative_point":[x,y],"nearest_camera_center_m":round(min(d),3),
                   "camera_center_count_inside_2km":sum(x<2000 for x in d),
                   "local_burst_records":[m for m,polys in blocks if any(p.covers(anchor) for p in polys)]}
    return result


def native(row):
    name=row["Name"].removesuffix(".SAFE")
    try:
        b,m,_=fetch(CMR,50_000,{"provider":"ASF","granule_ur":name+"-RAW"})
    except RuntimeError as e:
        return name[-4:],{"raw_catalogue":{"condition":str(e),"bytes":0},"archive":None,"object":None}
    i,=json.loads(b)["items"]
    url=next(x["URL"] for x in i["umm"]["RelatedUrls"] if x["Type"]=="GET DATA")
    try:
        _,first,link=fetch(url,64,prefix=64)
    except RuntimeError as e:
        return name[-4:],{"raw_catalogue":m,"archive":{"condition":str(e),"bytes":0},"object":None}
    second=None
    if link and urlsplit(link).hostname=="sentinel1.asf.alaska.edu":
        try:
            _,second,_=fetch(link,64,prefix=64)
        except RuntimeError as e:
            second={"condition":str(e),"bytes":0}
    return name[-4:],{"raw_catalogue":m,"archive":first,"object":second}


def run():
    with ThreadPoolExecutor(9) as pool:
        archive=pool.submit(usgs_archive)
        metadata=pool.submit(usgs_metadata)
        catalogue=pool.submit(survey_catalogue)
        focus=pool.submit(bursts)
        nbs=pool.submit(fetch,NBS,180_000)
        optical,points=archive.result()
        bdoc,blocks=focus.result()
        rm,parents=catalogue.result()
        ng,nm,_=nbs.result()
        support=unary_union([p for _,polys in blocks for p in polys])
        in_common=sorted(k for k,v in points.items() if support.covers(v))
        assert len(in_common)==60
        picked=sorted({min(points),max(points),max(in_common)})
        jpg=list(pool.map(jpeg_header,picked))
        archives=dict(pool.map(native,parents))
        usgs_meta=metadata.result()
    begin=dt(parents[0]["ContentDate"]["Start"])
    last=next(x for x in jpg if x["file_stem"]==max(points))
    overlap_last=next(x for x in jpg if x["file_stem"]==max(in_common))
    return {"USGS_metadata":usgs_meta,"USGS_archive":optical,
            "JPEG_headers":jpg,"CDSE":rm,"CDSE_parents":parents,"ASF_bursts_catalogue":bdoc,
            "common_camera_centers_count":len(in_common),"last_common_camera_center_filename":max(in_common),
            "landmark_relations":near_station(points,blocks),"ground_footprints_per_frame":0,
            "USGS_last_sample_gps_to_first_parent_start_s":(begin-dt(last["EXIF_GPS_UTC"])).total_seconds(),
            "last_nominal_common_center_gps_to_first_parent_start_s":
                (begin-dt(overlap_last["EXIF_GPS_UTC"])).total_seconds(),
            "anonymous_raw_access":archives,
            "NBS_catalogue":nm|{"exact_products_in_catalogue":
               [p["Name"] for p in parents if p["Name"].removesuffix(".SAFE").encode() in ng]},
            "airborne_scientific_optical_pixels_decoded":0,"native_echo_bytes":0,
            "native_radar_authentication_used":False,"independently_scoreable_water_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("receipt",type=Path)
    cli.parse_args().receipt.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf8")
