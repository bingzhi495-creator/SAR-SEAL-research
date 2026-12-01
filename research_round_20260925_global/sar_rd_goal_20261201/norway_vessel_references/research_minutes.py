"""Count civil research-vessel minute observations against four historical nominal radar footprints."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import threading
from urllib.parse import urljoin
from xml.etree import ElementTree
from dateutil.parser import parse as parse_utc

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
DAYS = ("2019-03-10","2019-06-10","2021-07-30","2024-03-11")
CAT = "https://tds.coaps.fsu.edu/thredds/catalog/samos/data/{}/catalog.xml"
DAP = "https://tds.coaps.fsu.edu/thredds/dodsC/"
GRADE = ("research","intermediate","quick")
LINK = "{http://www.w3.org/1999/xlink}href"
THREAD = threading.local()


def client():
    if not hasattr(THREAD,"session"):
        sess=requests.Session()
        sess.trust_env=False
        sess.mount("https://",HTTPAdapter(max_retries=Retry(total=2,backoff_factor=.5,status_forcelist=(429,500,502,503,504))))
        THREAD.session=sess
    return THREAD.session


def footprints(project,data):
    module=HERE.parent/"north_atlantic_source_check/coverage.py"
    spec=importlib.util.spec_from_file_location("legacy_footprints",module)
    geo=importlib.util.module_from_spec(spec);spec.loader.exec_module(geo)
    cache=data/"independent_pass_inventory/catalog_cache"
    records={}
    for name in cache.glob("cmr*.json"):
        records.update(json.loads(name.read_bytes()))
    ocean=json.loads((cache/"ocean.json").read_bytes())["features"]
    sea=unary_union([shapely.make_valid(shape(i["geometry"])).intersection(geo.REGIONS["northern"]) for i in ocean])
    zones=json.loads((data/"north_atlantic_source_check/zones.geojson").read_bytes())["features"]
    jurisdiction=unary_union([shapely.make_valid(shape(z["geometry"])) for z in zones])
    expected=json.loads((module.parent/"coverage.json").read_bytes())["intersecting_products"]
    with (project/"independent_pass_inventory/inventory.csv").open(encoding="utf8") as f:
        rows=[r for r in csv.DictReader(f) if r["date_utc"] in DAYS]
    assert len(rows)==len(DAYS) and {r["date_utc"] for r in rows}==set(DAYS)
    output={}
    for r in rows:
        day=r["date_utc"];name=r["official_echo_collection"]
        first,last=name.split("-")[5:7]
        fmt=lambda t:datetime.strptime(t.upper(),"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        start,end=fmt(first),fmt(last)
        assert first[0:8]==day.replace("-","") and 0<(end-start).total_seconds()<60
        hits=[v for k,v in records.items() if geo.product_match(k,name)]
        if not hits:
            path,=cache.glob("cdse_"+first.upper()+".json")
            product,=[v for v in json.loads(path.read_bytes())["value"] if geo.product_match(v["Name"],name)]
            raw=geo.rings(product["GeoFootprint"]["coordinates"])
        else:
            item,=hits
            raw=geo.rings(item["points"])
        domain=raw.intersection(sea).intersection(jurisdiction)
        area=geo.projected_km2(domain)
        old,=[h for h in expected if h["day"]==day]
        assert abs(area-sum(old["zone_overlap_km2"].values()))<.01
        output[day]=start,end,raw,domain,area
    return output


@lru_cache(maxsize=256)
def get(url):
    # Original catalogue XML may be reused from the prior ordinary public SAMOS copy.
    if url.endswith("catalog.xml"):
        old=CATCACHE/sha256(url.encode()).hexdigest()
        if old.is_file():
            return old.read_bytes()
    r=client().get(url,timeout=(10,30))
    r.raise_for_status()
    assert len(r.content)<6_000_000
    return r.content


def refs(url):
    return [urljoin(url,n.attrib[LINK]) for n in ElementTree.fromstring(get(url)).findall(".//{*}catalogRef")]


def select_days():
    tasks=[]
    for rank,grade in enumerate(GRADE):
        tasks.extend((rank,u) for u in refs(CAT.format(grade)))
    years={x[:4] for x in DAYS}
    with ThreadPoolExecutor(6) as ex:
        member_lists=list(ex.map(lambda p:refs(p[1]),tasks))
        catalogs=[(rank,year) for (rank,_),items in zip(tasks,member_lists) for year in items if year.split("/")[-2] in years]
        def read(item):
            rank,url=item; root=ElementTree.fromstring(get(url)); found=[]
            for n in root.findall(".//{*}dataset"):
                path=n.get("urlPath")
                if not path:continue
                name=path.rsplit("/",1)[-1]
                for d in DAYS:
                    if "_"+d.replace("-","")+"v" in name:
                        match=re.fullmatch(r"(.+)_(\d{8})v(\d+)\.nc",name)
                        assert match
                        found.append((d,match[1],(rank,-int(match[3]),path)))
            return found
        result=list(ex.map(read,catalogs))
    versions=defaultdict(list)
    for file_list in result:
        for d,platform,item in file_list:versions[d,platform].append(item)
    picks={key:min(v) for key,v in versions.items()}
    return picks,dict(platform_grade_catalogues=len(tasks),platform_year_grade_catalogues=len(catalogs),
        candidate_day_versions=sum(map(len,versions.values())),grade_selection="research first, intermediate second, quick third; latest version at retained grade")


def variables(day,item):
    rank,_,path=item
    base=DAP+path
    das=get(base+".das").decode()
    clock=re.search(r'\btime\s*\{([^}]+)',das).group(1)
    units=re.search(r'String units "([^"]+)"',clock).group(1)
    epoch=datetime(1980,1,1,tzinfo=timezone.utc)
    midnight=(datetime.fromisoformat(day).replace(tzinfo=timezone.utc)-epoch).total_seconds()
    raw=get(base+".ascii?time,lat,lon").decode().split("---------------------------------------------")[1]
    arr=[]
    for key in ("time","lat","lon"):
        m=re.search(r"^"+key+r"\[(\d+)\]\s*\n([^\n]+)",raw,re.M)
        values=np.fromstring(m[2],sep=",")
        assert len(values)==int(m[1])
        arr.append(values)
    tt,lat,lon=arr
    assert len(tt)==len(lat)==len(lon)
    ok=np.isfinite(tt)&np.isfinite(lon)&np.isfinite(lat)&(abs(lat)<=90)&(lon>=-180)&(lon<=360)
    if units.lower()=="hhmmss utc":
        # One public time coordinate declares HHMMSS but contains elapsed UTC minutes.
        # Independently read the archive's separate calendar date and wall clock before accepting it.
        wall=get(base+".ascii?date,time_of_day").decode().split("---------------------------------------------")[1]
        metadata={}
        for key in ("date","time_of_day"):
            m=re.search(r"^"+key+r"\[(\d+)\]\s*\n([^\n]+)",wall,re.M)
            metadata[key]=np.fromstring(m[2],sep=",")
            assert len(metadata[key])==int(m[1])==len(tt)
        assert np.all(metadata["date"][ok]==int(day.replace("-","")))
        clockval=metadata["time_of_day"][ok]
        hours=np.floor(clockval/10000);minutes=np.floor(clockval/100)%100;seconds=clockval%100
        assert np.all((hours>=0)&(hours<24)&(minutes>=0)&(minutes<60)&(seconds>=0)&(seconds<60))
        sec=midnight+3600*hours+60*minutes+seconds
        if np.array_equal(tt[ok],clockval):
            units+=" (independently matched date and clock)"
        else:
            assert np.array_equal(sec,60*tt[ok])
            units+=" (coordinate metadata inconsistent; all rows cross-checked to date/time_of_day and elapsed 1980 UTC minutes)"
    else:
        step,origin=re.fullmatch(r"(minutes?|seconds?|hours?|days?) since (.+)",units,re.I).groups()
        base_time=parse_utc(origin.strip())
        if base_time.tzinfo is None:base_time=base_time.replace(tzinfo=timezone.utc)
        seconds={"minute":60,"second":1,"hour":3600,"day":86400}[step.lower().rstrip("s")]
        sec=seconds*tt[ok]+(base_time-epoch).total_seconds()
    assert np.all((sec>=midnight)&(sec<midnight+86400)) and len(np.unique(sec))==len(sec)
    return sec,(lon[ok]+180)%360-180,lat[ok],int(len(ok)-ok.sum()),rank,units


def institute(day,domain):
    """Read a second official scientific-underway source, preserving its coarser actual cadence."""
    base="https://erddap.marine.ie/erddap/tabledap/imipublicunderway.csv"
    query="time,latitude,longitude,ices_platform_code&time>="+day+"T00:00:00Z&time<="+day+"T23:59:59Z"
    r=requests.get(base+"?"+query,timeout=(15,40))
    if r.status_code==404:
        assert "no matching results" in r.text.lower()
        return dict(observations=0,platforms=0,no_data_reply=True)
    r.raise_for_status()
    rows=csv.DictReader(io.StringIO(r.text))
    assert rows.fieldnames==["time","latitude","longitude","ices_platform_code"]
    units=next(rows);assert units["time"]=="UTC" and units["latitude"]=="degrees_north" and units["longitude"]=="degrees_east"
    positions=defaultdict(dict)
    for row in rows:
        t=datetime.fromisoformat(row["time"].replace("Z","+00:00"));assert t.date().isoformat()==day
        x,y=float(row["longitude"]),float(row["latitude"])
        if not (-180<=x<=180 and -90<=y<=90):continue
        track=positions[row["ices_platform_code"]]
        if t in track:assert track[t]==(x,y)
        track[t]=x,y
    start,end,foot,water,_=domain
    out=Counter()
    gaps=[]
    for samples in positions.values():
        t=sorted(samples)
        lon,lat=np.array([samples[v] for v in t]).T
        delta=np.array([max(0.,(start-v).total_seconds(),(v-end).total_seconds()) for v in t])
        if len(t)>1:gaps.extend(np.diff([v.timestamp() for v in t]).tolist())
        out["observations"]+=len(t);out["platforms"]+=1
        for key,g in (("global",np.ones(len(t),bool)),("nominal_full_footprint",shapely.intersects_xy(foot,lon,lat)),
                      ("nominal_norwegian_water",shapely.intersects_xy(water,lon,lat))):
            for span,e in (("day",np.ones(len(t),bool)),("during_acquisition",delta==0),("within_30s",delta<=30),("within_5min",delta<=300)):
                out[key+"_"+span+"_observations"]+=int((g&e).sum())
                out[key+"_"+span+"_platforms"]+=int((g&e).any())
    return dict(**out,median_observed_spacing_seconds=float(np.median(gaps)) if gaps else None,no_data_reply=False)


def main(project,data):
    global CATCACHE
    if (project/"denmark_sar_teacher/private/geodeps").is_dir():
        sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    CATCACHE=data/"public_identity_evidence/public_data"
    domains=footprints(project,data)
    picks,catalog=select_days()
    events=Counter();grades=defaultdict(Counter);clocks=defaultdict(Counter)
    def sample(item):
        (day,_),value=item
        return day,variables(day,value)
    with ThreadPoolExecutor(6) as ex:
        for day,(t,lon,lat,invalid,rank,units) in ex.map(sample,picks.items()):
            start,end,foot,water,_=domains[day]
            epoch=datetime(1980,1,1,tzinfo=timezone.utc)
            lo,hi=[(v-epoch).total_seconds() for v in (start,end)]
            distance=np.maximum.reduce([lo-t,t-hi,np.zeros(len(t))])
            f=shapely.intersects_xy(foot,lon,lat)
            w=shapely.intersects_xy(water,lon,lat)
            assert np.all(~w|f)
            events[day,"files"]+=1
            events[day,"valid_daily_observations"]+=len(t)
            events[day,"distinct_platform_minute_bins"]+=len(np.unique(np.floor(t/60)))
            events[day,"outside_coordinate_or_time_range"]+=invalid
            grades[day][GRADE[rank]]+=1
            clocks[day][units]+=1
            for scope,inside in (("global",np.ones(len(t),bool)),("nominal_full_footprint",f),("nominal_norwegian_water",w)):
                for tag,when in (("day",np.ones(len(t),bool)),("during_acquisition",distance==0),("within_30s",distance<=30),("within_5min",distance<=300)):
                    sel=inside&when
                    events[day,scope+"_"+tag+"_observations"]+=int(sel.sum())
                    events[day,scope+"_"+tag+"_platforms"]+=int(sel.any())
    report={}
    for d in DAYS:
        start,end,_,__,area=domains[d]
        report[d]=dict(start_utc=start.isoformat(),end_utc=end.isoformat(),nominal_domain_km2=round(area,3),
            samos_grades=dict(grades[d]),samos_clock_formats=dict(clocks[d]),samos={key:v for (day,key),v in events.items() if day==d},
            second_research_underway=institute(d,domains[d]))
    out=dict(source="https://tds.coaps.fsu.edu/thredds/catalog_samos.xml",
             samos_platform_scope="SAMOS collects scientific shipboard observations from research vessels and selected voluntary observing ships; no research-only subclass is inferred from a file name.",
             samos_program="https://samos.coaps.fsu.edu/html/",
             observed_variables=["SAMOS UTC time interpreted in each file's metadata units","latitude","longitude"],
             second_source="https://erddap.marine.ie/erddap/info/imipublicunderway/index.html",
             sources_pooled_across_platforms=False,
             domain="Source-catalogue L0 enclosing polygon, and its Norwegian zone intersection with the prior published ocean mask. The enclosing polygon is an upper bound before signal geometry and detection.",
             time="Inclusive acquisition start/end, plus 30 s and 5 min symmetric tolerance. Day window is full UTC day.",
             grades_and_catalogues=catalog,days=report,independent_of_ais_and_vms=True,
             coverage_is_complete_for_maritime_objects=False,new_exhaustive_groundtruth_area_km2=0,
             restriction="Coordinates and timing are checked for finite values/range. Minute samples persist within each source UTC day; space tests do not interpolate position between minutes. Original records and platform names are not included.",
             engineering_detection_scores=None)
    (HERE/"research_minutes.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)

