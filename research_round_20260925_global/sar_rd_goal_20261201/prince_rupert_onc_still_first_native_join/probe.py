"""Join public, timestamped ONC photo availability to exact alternative Sentinel-1 bursts."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shapely.geometry import Point,Polygon,box

ONC="https://data.oceannetworks.ca/"
CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR="https://cmr.earthdata.nasa.gov/search/granules.umm_json"
UMBRA="https://api.umbra-py.space/search"
NBS="https://nbstds.met.no/thredds/catalog/nbsArchive/"
BOX=(-130.43,54.23,-130.30,54.32)
CHANNEL=(-130.36,54.25)
CAMERAS={"Ridley":23523,"Digby":23525}
PHASES=(("2024-05-01","2024-07-01"),
        ("2025-05-01","2025-06-01"))
CONTROL=("2024-05-29","2025-05-06","2025-05-18")


def fetch(url,p=None,maximum=120_000,range_bytes=None):
    h={"Accept-Encoding":"identity"}
    if range_bytes:
        h["Range"]=f"bytes=0-{range_bytes-1}"
        maximum=range_bytes
    for attempt in range(2):
        try:
            with requests.Session() as s:
                s.auth=lambda r:r
                with s.get(url,params=p,timeout=(5,8),stream=True,allow_redirects=False,
                           headers=h) as r:
                    raw=r.raw.read(maximum if range_bytes else maximum+1,decode_content=True)
                    assert len(raw)<=maximum
                    meta={"source":r.url,"http":r.status_code,"bytes":len(raw),
                          "sha256":sha256(raw).hexdigest(),"content_range":r.headers.get("Content-Range")}
                    target=r.headers.get("Location")
                    if target:
                        meta["redirect_host"]=urlsplit(target).hostname
                    if r.status_code not in (429,502,503,504) or attempt==1:
                        return raw,meta,target
        except requests.RequestException as e:
            if attempt==1:
                return b"",{"source":url,"condition":type(e).__name__},None
    raise RuntimeError("No bounded response")


def dt(t):
    return datetime.fromisoformat(t.replace("Z","+00:00"))


def photo(task):
    date,(name,camera)=task
    p={"deviceid":camera,"startdate":date+"T02:15:00.000Z","enddate":date+"T02:31:00.000Z",
       "operationtype":8,"startIndex":0,"numberofrecords":12}
    raw,meta,_=fetch(ONC+"DataFileService",p)
    assert meta["http"]==200
    j=json.loads(raw)
    assert j["startIndex"]==0 and 0<=j["recordsReturned"]==len(j["records"])<12
    rows=[r for r in j["records"] if r["dataProductFormatId"]==68]
    assert all(r["dateFrom"]==r["dateTo"] and r["filename"].endswith("Z.jpg") for r in rows)
    return date,name,meta,rows


def radar_phase(pair):
    start,end=pair
    ring=",".join(f"{x} {y}" for x,y in box(*BOX).exterior.coords)
    p={"$filter":"Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') and "+
       f"ContentDate/Start ge {start}T00:00:00Z and ContentDate/Start lt {end}T00:00:00Z and "+
       f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({ring}))')",
       "$select":"Name,Id,ContentDate","$top":100}
    b,m,_=fetch(CDSE,p)
    j=json.loads(b)
    assert m["http"]==200 and not j.get("@odata.nextLink")
    return m,j["value"]


def burst(day):
    p={"collection_concept_id":"C2709161906-ASF","bounding_box":",".join(map(str,BOX)),
       "temporal":f"{day}T02:19:15Z,{day}T02:29:15Z","page_size":28}
    raw,meta,_=fetch(CMR,p)
    j=json.loads(raw)
    rows=[]
    assert meta["http"]==200 and len(j["items"])<28
    for r in j["items"]:
        u=r["umm"]
        geom=u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        ps=[Polygon([(v["Longitude"],v["Latitude"]) for v in q["Boundary"]["Points"]]) for q in geom]
        if any(p.covers(Point(CHANNEL)) for p in ps):
            rows.append({"name":u["GranuleUR"],"id":r["meta"]["concept-id"],
                         "clock":u["TemporalExtent"]["RangeDateTime"]})
    assert len(rows)==2
    assert len({tuple(r["clock"].values()) for r in rows})==1
    return day,meta|{"records":rows}


def commercial():
    p={"bbox":"-130.53,54.1,-130.15,54.4","limit":30}
    raw,meta,_=fetch(UMBRA,p)
    assert meta["http"]==200
    features=json.loads(raw)["features"]
    return meta|{"items":[{"id":x["id"],"clock":x["properties"]["datetime"],
                          "has_cphd_asset":any(k.lower()=="cphd" for k in x["assets"])}
                         for x in features]}


def native(task):
    day,products,burst=task
    clock=burst["records"][0]["clock"]
    lower,upper=map(dt,(clock["BeginningDateTime"],clock["EndingDateTime"]))
    within=[p for p in products if dt(p["ContentDate"]["Start"])<=lower and
            upper<=dt(p["ContentDate"]["End"])]
    checks={}
    for product in within:
        name=product["Name"].removesuffix(".SAFE")
        data,meta,_=fetch(CMR,{"provider":"ASF","granule_ur":name+"-RAW"})
        entries=json.loads(data)["items"]
        granule,=entries
        asset=next(d["URL"] for d in granule["umm"]["RelatedUrls"] if d["Type"]=="GET DATA")
        _,a,loc=fetch(asset,range_bytes=64)
        b={}
        if loc and urlsplit(loc).hostname=="sentinel1.asf.alaska.edu":
            _,b,_=fetch(loc,range_bytes=64)
        checks[name]={"raw_cmr":meta|{"concept":granule["meta"]["concept-id"]},
                      "asf_request":a,"asf_next_hop_request":b}
    platform=products[0]["Name"][:3]
    raw,meta,_=fetch(NBS+platform+"/"+day.replace("-","/")+"/IW/catalog.xml",maximum=180_000)
    meta["exact_parent_names_in_catalogue"]=[p["Name"] for p in within
                    if p["Name"].removesuffix(".SAFE").encode() in raw] if meta.get("http")==200 else None
    return day,{"met_public_raw_catalogue":meta,"asf_exact_burst_parent_checks":checks}


def optical_control(photo):
    target=next(n for n in photo if n["dateFrom"].endswith("02:20:01.000Z"))
    data,link,_=fetch(ONC+"DataFileService",{"operationtype":7,"dataFileId":target["dataFileId"]})
    info=json.loads(data)
    assert info["dateFrom"]==target["dateFrom"]
    _,pixel,_=fetch(ONC+"api/archivefile/download",{"filename":target["filename"]},range_bytes=1024)
    return {"exact_utc_file_metadata":link|{"dateFrom":info["dateFrom"],"dateTo":info["dateTo"],
                                           "declared_jpeg_bytes":info["uncompressedFileSize"]},
            "documented_pixel_endpoint":pixel}


def run():
    with ThreadPoolExecutor(8) as pool:
        commercial_f=pool.submit(commercial)
        photographic=pool.map(photo,[(d,c) for d in CONTROL for c in CAMERAS.items()])
        joins=list(photographic)
        # Extend from two positive ONC date cohorts, search all catalogued passes here.
        assert all(any(day==d and name=="Ridley" and rows for day,name,_,rows in joins)
                   for d in CONTROL)
        phase=list(pool.map(radar_phase,PHASES))
        by_day=defaultdict(list)
        for _,rows in phase:
            for row in rows:
                by_day[row["ContentDate"]["Start"][:10]].append(row)
        satellites=dict(pool.map(burst,sorted(by_day)))
        photos=joins+list(pool.map(photo,[(day,cam) for day in sorted(by_day)
                             if day not in CONTROL for cam in CAMERAS.items()]))
        exact=dict(pool.map(native,[(d,by_day[d],satellites[d]) for d in CONTROL]))
        still=optical_control(next(rows for day,cam,_,rows in photos
                                  if day=="2025-05-06" and cam=="Ridley"))
        wide=commercial_f.result()
    coherence={}
    for day,name,m,rows in photos:
        t=satellites[day]["records"][0]["clock"]
        a,b=map(dt,(t["BeginningDateTime"],t["EndingDateTime"]))
        times=sorted(q["dateFrom"] for q in rows)
        offsets=[((pt-a).total_seconds() if pt<a else (pt-b).total_seconds() if pt>b else 0)
                 for pt in map(dt,times)]
        coherence.setdefault(day,{})[name]=m|{"photo_clocks_utc":times,
            "signed_min_distance_to_burst_s":round(min(offsets,key=abs),6) if offsets else None,
            "strictly_same_window_photo_count":sum(x==0 for x in offsets)}
    return {"search_box_wgs84":BOX,"fixed_public_channel_point_lonlat":CHANNEL,
            "cdse_raw_products_for_dates":dict(by_day),
            "cdse_queries":[k for k,_ in phase],"exact_local_dual_polarization_bursts":satellites,
            "photo_first_clock_joins":coherence,"three_native_path_controls":exact,
            "closest_photo_legal_access":still,"community_umbra_query":wide,
            "new_images_with_confirmed_same_burst_exposure":0,
            "new_scientific_raw_bytes":0,"new_independently_scoreable_water_km2":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")
