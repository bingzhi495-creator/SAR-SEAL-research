"""Audit the public Limhamn marina camera archives for Sentinel-1A C1E0."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from PIL import Image
from pyproj import Transformer
import requests
from shapely.geometry import Point, Polygon, box
from shapely.ops import transform, unary_union
from urllib3.util import Retry


OPERATOR = "https://www.smabatshamnen.se/webcam/"
TOUR = "https://www.tourispo.com/museum/disgusting-food-museum-malmoe/webcam/harbor-malmoe-limhamns.htm"
CDX = "https://web.archive.org/cdx/search/cdx"
AVAILABLE = "https://archive.org/wayback/available"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
RAW = "S1A_IW_RAW__0SDV_20240403T052434_20240403T052507_053265_0674B9_C1E0"
MARINA = Point(12+55/60,55+35/60)
MARINA_COORDINATE_SOURCE = "https://www.havneguide.dk/sites/default/files/2025-05/frihavnsordningen-fh25.pdf#page=1"
TARGET = datetime.fromisoformat("2024-04-03T05:25:05.045288+00:00")
DAY = TARGET.strftime("%Y%m%d")


def fetch(url, limit, *, query=None, partial=False):
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=.4, status_forcelist=[502,503,504], allowed_methods={"GET"})
        session.mount("https://",requests.adapters.HTTPAdapter(max_retries=retry))
        with session.get(url,params=query,auth=lambda obj:obj,timeout=(8,17),stream=True,
                         headers={"Accept-Encoding":"identity"}) as response:
            success = response.status_code == 200
            body = response.raw.read(limit+1 if success and not partial else min(limit,8192),
                                     decode_content=True)
            if len(body)>limit:
                raise ValueError("Response exceeds scan bound")
            proof = dict(url=requests.Request("GET",url,params=query).prepare().url,
                         status=response.status_code,bytes=len(body),sha256=sha256(body).hexdigest(),
                         prefix_only=partial or not success,media_type=response.headers.get("Content-Type"))
            if response.headers.get("Memento-Datetime"):
                proof["memento_datetime"]=response.headers["Memento-Datetime"]
            return body, proof, response.headers.get("Last-Modified")


def required(url,limit,query=None):
    body,proof,_ = fetch(url,limit,query=query)
    if proof["status"] != 200:
        raise ValueError("Public catalogue did not return the complete response")
    return body,proof


def polygon(item):
    rings = []
    for group in item["polygons"]:
        for entry in group:
            ll = [float(x) for x in entry.split()]
            rings.append(Polygon(zip(ll[1::2],ll[::2])))
    return unary_union(rings)


def radar(root):
    raw,p0=required(CMR,70_000,{"provider":"ASF","producer_granule_id":RAW,"page_size":10})
    mother=json.loads(raw)["feed"]["entry"]
    a=mother[0]
    if any(x["producer_granule_id"]!=RAW or not polygon(a).equals(polygon(x)) for x in mother):
        raise ValueError("Mismatched CMR raw product")
    q=dict(collection_concept_id="C2709161906-ASF",temporal="2024-04-03T05:23:50Z,2024-04-03T05:25:55Z",
           point=f"{MARINA.x},{MARINA.y}",page_size=100)
    raw_look,p1=required(CMR,200_000,q)
    unfiltered=json.loads(raw_look)["feed"]["entry"]
    if len(unfiltered)>=100:
        raise ValueError("Catalogue reached the bounded granule cap")
    looks=[]
    for row in unfiltered:
        if not any("_053265_0674B9_" in l.get("href","") for l in row["links"]):
            continue
        if polygon(row).covers(MARINA):
            looks.append(dict(title=row["title"],cmr_id=row["id"],utc=[row["time_start"],row["time_end"]]))
    rels={"group33":"denmark_april_iw2_focused_reference/grid500_common_minus6.json",
          "group30":"denmark_other_iw2_admission/grid30_500_common_minus6.json"}
    local_proj=32633
    harbour_transform=Transformer.from_crs(4326,local_proj,always_xy=True).transform
    distances={}
    for name,path in rels.items():
        payload=(root/path).read_bytes()
        grid=json.loads(payload)
        d=grid["cell_size_m"]/2
        poly=unary_union([box(x-d,y-d,x+d,y+d) for x,y in grid["centers_6933"]])
        grid_transform=Transformer.from_crs(grid["epsg"],local_proj,always_xy=True).transform
        distances[name]=dict(input=path,sha256=sha256(payload).hexdigest(),cells=len(grid["centers_6933"]),
                             distance_to_marina_reference_km=round(transform(grid_transform,poly).distance(
                                 transform(harbour_transform,MARINA))/1000,6))
    return dict(raw=RAW,raw_catalogue=p0,burst_catalogue=p1,
                raw_utc=[a["time_start"],a["time_end"]],
                mother_covers_marina_reference=polygon(a).covers(MARINA),
                marina_geography_scope="published reference point, without camera field-of-view georegistration",
                marina_coordinate_source=MARINA_COORDINATE_SOURCE, exact_datatake_footprints_at_reference=looks,
                common_support_distance=distances)


def operator():
    raw,proof=required(OPERATOR,320_000)
    html=BeautifulSoup(raw,"html.parser")
    images=[]
    for img in html.select("img[src]"):
        source=img["src"]
        parts=urlsplit(source)
        if parts.hostname in ("smabatshamnen.se","www.smabatshamnen.se") and parts.path.startswith("/kamera/"):
            if not parts.path.endswith(".jpg") or parts.query:
                raise ValueError("Unexpected webcam source form")
            images.append(source)
    if len(images)!=9 or len(set(images))!=9:
        raise ValueError("The producer page no longer matches the verified nine-camera index")
    return images,proof


def history(source):
    jobs={"day":(CDX,{"url":source,"from":DAY,"to":DAY,"output":"json","filter":"statuscode:200",
                      "fl":"timestamp,mimetype","limit":30}),
          "nearest":(AVAILABLE,{"url":source,"timestamp":TARGET.strftime("%Y%m%d%H%M%S")})}
    audits={}
    for key,(url,q) in jobs.items():
        raw,receipt,_=fetch(url,26_000,query=q)
        value=None
        if receipt["status"]==200:
            result=json.loads(raw)
            if key=="day":
                if len(result)>=31 or (result and result[0]!=["timestamp","mimetype"]):
                    raise ValueError("Exact-day archive query may require pagination")
                value=[dict(timestamp=line[0],mimetype=line[1]) for line in result[1:]]
            else:
                hit=result.get("archived_snapshots",{}).get("closest",{})
                if hit.get("available"):
                    stamp=datetime.strptime(hit["timestamp"],"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    archived=urlsplit(hit["url"])
                    if archived.hostname!="web.archive.org" or not archived.path.startswith("/web/"+hit["timestamp"]+"/"):
                        raise ValueError("The capture receipt points outside the verified public archive")
                    value=dict(archival_timestamp_utc=stamp.isoformat(),
                               offset_seconds=round((stamp-TARGET).total_seconds(),3),reported_status=hit["status"],
                               archive_url=archived._replace(scheme="https").geturl())
        audits[key]=dict(receipt=receipt,result=value)
    return dict(source=source,**audits)


def jpeg(source):
    raw,proof,modified=fetch(source,8192,partial=True)
    if proof["status"]!=200 or not raw.startswith(b"\xff\xd8"):
        return dict(receipt=proof, provenance_only=True, dimensions=None)
    with Image.open(io.BytesIO(raw)) as image:
        return dict(receipt=proof,dimensions=list(image.size),last_modified_http=modified,
                    jpeg_format=image.format,has_exposure_exif=bool(image.getexif().get(36867)),provenance_only=True)


def tour_archive():
    raw,proof=required(TOUR,150_000)
    page=BeautifulSoup(raw,"html.parser")
    selector=page.select_one("input#archiveDate")
    start=date(*(int(selector.get("data-min-date-"+x)) for x in ("year","month","day")))
    images=page.select("#webcam-archive-today [data-image-url]")
    displayed={urlsplit(x["data-image-url"]).path.split("/")[2:5][0] for x in images}
    return dict(receipt=proof,first_selectable_date=start.isoformat(),target_date_supported=TARGET.date()>=start,
                recent_archive_frame_links=len(images),recent_archive_years=sorted(displayed))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuation",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    views,origin=operator()
    with ThreadPoolExecutor(3) as pool:
        geo=pool.submit(radar,args.continuation)
        tour=pool.submit(tour_archive)
        index=pool.map(history,views)
        live=pool.map(jpeg,[x for x in views if any(x.endswith(k) for k in (
            "HARBOUR%20ENTRANCE.jpg","HARBOUR%20OFFICE%20WEST.jpg","MSS%20WEST.jpg"))])
        report=dict(radar=geo.result(),operator_origin=origin,marina_webcam_views=list(index),
                    jpeg_header_controls=list(live),tour_archive=tour.result(),
                    independently_verified_boat_labels=0,verified_coincident_water_km2=0,
                    archived_raw_images_or_waveforms_retained=False)
    successful=[x["nearest"]["result"] for x in report["marina_webcam_views"] if x["nearest"]["result"]]
    nearest=min(successful,key=lambda row:abs(row["offset_seconds"]))
    report["nearest_archived_jpeg_header_control"]=dict(archive_index=nearest,
        header=jpeg(nearest["archive_url"]))
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
