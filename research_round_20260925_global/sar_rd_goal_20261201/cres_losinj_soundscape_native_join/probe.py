"""Bounded anonymous audit of published SOUNDSCAPE vessel clocks against native Sentinel-1 IW."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import fitz
import requests
from shapely.geometry import Point, Polygon

KEEP = "https://keep.eu/api/project-attachment/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
NBS = "https://nbstds.met.no/thredds/catalog/nbsArchive/"
SITES = {
    "Susak": {"bbox":(14.22,44.44,14.36,44.55), "station":(14.288216667,44.492416667), "page":16},
    "Losinj":{"bbox":(14.55,44.52,14.60,44.57), "station":(14.57469,44.54597), "page":18}
}
DATES = {2020:("2020-06-01","2021-01-01"), 2021:("2021-01-01","2021-05-01")}
ROW = re.compile(r"^\s*(\d+)\s+\d+,\d+\s+\d+,\d+\s+\d+\s+.+?\s+(\d+)\s+(\d+)\s+(\d+)\s+\d+\s*$",re.M)


def fetch(url, maximum, params=None, probe=False):
    headers={"Accept-Encoding":"identity"}
    if probe:
        headers["Range"]="bytes=0-63"
    with requests.Session() as s:
        s.auth=lambda prepared: prepared
        with s.get(url,params=params,headers=headers,timeout=(6,15),
                   stream=True,allow_redirects=False) as r:
            b=r.raw.read(maximum if probe else maximum+1,decode_content=True)
            assert len(b)<=maximum
            out={"url":r.url,"http":r.status_code,"bytes":len(b),"sha256":sha256(b).hexdigest()}
            link=r.headers.get("Location")
            if link:
                parts=urlsplit(link)
                out["redirect_origin_and_path"]=f"{parts.scheme}://{parts.netloc}{parts.path}"
            if r.headers.get("Content-Range"):
                out["content_range"]=r.headers["Content-Range"]
            return b,out,link


def published(doc_number):
    b,m,_=fetch(f"{KEEP}{doc_number}/get_file/",2_300_000)
    assert m["http"]==200 and b.startswith(b"%PDF")
    with fitz.open(stream=b,filetype="pdf") as pdf:
        if doc_number==53197:
            assert "data on boat traffic" in pdf[25].get_text().lower()
            return m|{"pages":len(pdf)}
        metadata=" ".join(pdf[6].get_text(sort=True).split())
        assert "June 2020 until April 2021" in metadata and "month of May is missing" in metadata
        result={}
        for site,s in SITES.items():
            t=pdf[s["page"]-1].get_text(sort=True)
            result[site]=[]
            for _,month,day,minute in ROW.findall(t):
                month,day,minute=map(int,(month,day,minute))
                year=2020 if month>=6 else 2021
                result[site].append(datetime(year,month,day,minute//100,minute%100,tzinfo=timezone.utc))
        assert len(result["Susak"])==9 and len(result["Losinj"])==20
        return m|{"pages":len(pdf)},result


def catalogue(task):
    local,year=task
    t0,t1=DATES[year]
    x,y,u,v=SITES[local]["bbox"]
    shape=f"{x} {y},{u} {y},{u} {v},{x} {v},{x} {y}"
    p={"$filter":"Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW') and "+
       f"ContentDate/Start ge {t0}T00:00:00Z and ContentDate/Start lt {t1}T00:00:00Z and "+
       f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({shape}))')",
       "$select":"Name,Id,ContentDate","$top":1000}
    b,m,_=fetch(CDSE,100_000,p)
    j=json.loads(b)
    assert m["http"]==200 and not j.get("@odata.nextLink")
    assert len(j["value"])==(143 if year==2020 else 70)
    return local,year,m,j["value"]


def dt(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))


def gap(start,end,minute):
    return max((start-minute-timedelta(minutes=1)).total_seconds(),
               (minute-end).total_seconds(),0)


def nearest(windows,archive):
    pairs=[]
    by_count={str(k):0 for k in (0,1,2)}
    for time in windows:
        for q in archive:
            a,b=(dt(q["ContentDate"][k]) for k in ("Start","End"))
            if (a.date()-time.date()).days not in (-1,0,1):
                continue
            for offset in (0,1,2):
                minute=time-timedelta(hours=offset)
                distance=gap(a,b,minute)
                by_count[str(offset)]+=int(distance==0)
                pairs.append((distance,offset,time,q))
    distance,offset,time,q=min(pairs,key=lambda x:x[0])
    return {"nearest_parent":q,"nominal_published_minute":time.isoformat(),
            "offset_hours_subtracted":offset,"conservative_parent_gap_s":round(distance,6),
            "coincident_candidates_by_offset":by_count}


def qualified_catalogue(task):
    site,match=task
    p=match["nearest_parent"]
    name=p["Name"].removesuffix(".SAFE")
    a,b=(dt(p["ContentDate"][k]) for k in ("Start","End"))
    x,y=SITES[site]["station"]
    bounds=(x-.04,y-.04,x+.04,y+.04)
    params={"collection_concept_id":"C2709161906-ASF",
            "bounding_box":",".join(map(str,bounds)),"page_size":28,
            "temporal":",".join(z.isoformat().replace("+00:00","Z")
                          for z in (a-timedelta(seconds=15),b+timedelta(seconds=15)))}
    body,cmr,_=fetch(ASF,250_000,params)
    assert cmr["http"]==200
    raw=list(json.loads(body)["items"])
    local=[]
    for item in raw:
        doc=item["umm"]
        polygons=doc["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        regions=[Polygon([(v["Longitude"],v["Latitude"]) for v in q["Boundary"]["Points"]])
                 for q in polygons]
        if any(poly.covers(Point(x,y)) for poly in regions):
            local.append({"title":doc["GranuleUR"],"id":item["meta"]["concept-id"],
                          "time":doc["TemporalExtent"]["RangeDateTime"]})
    path=f"{name[:3]}/{a.strftime('%Y/%m/%d')}/IW/catalog.xml"
    try:
        native,nbs,_=fetch(NBS+path,160_000)
    except requests.RequestException as e:
        native,nbs=b"",{"url":NBS+path,"error":type(e).__name__,"bytes":0}
    _,direct,_=fetch("https://download.dataspace.copernicus.eu/odata/v1/Products("
                     +p["Id"]+")/$value",64,probe=True)
    bw,granule,_=fetch(ASF,60_000,{"provider":"ASF","granule_ur":name+"-RAW"})
    assert granule["http"]==200
    item,=json.loads(bw)["items"]
    official=next(x["URL"] for x in item["umm"]["RelatedUrls"] if x["Type"]=="GET DATA")
    _,first,redirect=fetch(official,64,probe=True)
    second=None
    if redirect and urlsplit(redirect).hostname=="sentinel1.asf.alaska.edu":
        _,second,_=fetch(redirect,64,probe=True)
    exact_gap=None
    if local:
        start={r["time"]["BeginningDateTime"] for r in local}
        end={r["time"]["EndingDateTime"] for r in local}
        assert len(start)==len(end)==1
        m=dt(match["nominal_published_minute"])-timedelta(hours=match["offset_hours_subtracted"])
        exact_gap=round(gap(dt(start.pop()),dt(end.pop()),m),6)
    return site,{"burst":cmr|{"box_items":len(raw),"station_covering_items":local,
                                     "conservative_clock_gap_s":exact_gap},
                 "nbs":nbs|{"exact_name_present":name.encode() in native if nbs.get("http")==200 else None},
                 "cdse_direct":direct,"asf_catalogue":granule,
                 "asf_data_first":first,"asf_data_second":second}


def run():
    with ThreadPoolExecutor(8) as pool:
        survey=pool.submit(published,53208)
        method=pool.submit(published,53197)
        radar=list(pool.map(catalogue,[(k,y) for k in SITES for y in DATES]))
        publication,times=survey.result()
        grouped={k:[r for s,_,_,rows in radar if s==k for r in rows] for k in SITES}
        results={k:nearest(a,grouped[k]) for k,a in times.items()}
        assert all(not n for a in results.values() for n in a["coincident_candidates_by_offset"].values())
        native=dict(pool.map(qualified_catalogue,results.items()))
        return {"agency_report_table_source":publication,"campaign_crosscheck":method.result(),
                "public_boxes_and_station_references":SITES,
                "table_positive_records":{k:len(a) for k,a in times.items()},
                "cdse":{f"{s}_{y}":m|{"raw_parents":len(r)} for s,y,m,r in radar},
                "time_joins":results,"bounded_native_access":native,"native_science_bytes":0,
                "new_independently_scoreable_water_km2":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipt",type=Path)
    p.parse_args().receipt.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf8")
