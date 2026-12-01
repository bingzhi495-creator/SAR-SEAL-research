"""Find the two nearest same-platform orbital repeats over a predefined historical search area."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys

from shapely.geometry import shape,mapping
from shapely.ops import unary_union

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
sys.path.insert(0,str(ROOT/"denmark_sar_teacher"))
from acquire import reply,write_atomic

URL="https://earth-search.aws.element84.com/v1"
DAYS=("20200719","20200724")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def footprint(day):
    if day==DAYS[0]:return ROOT/"third_development_footprint/additional"/day/"private"
    if day==DAYS[1]:return ROOT/"later_acquisitions"/day/"private"
    raise ValueError("Outside the two admitted development dates")


def safe_url(path):
    url=urlparse(path)
    if url.scheme!="s3" or url.netloc!="sentinel-s1-l1c" or not url.path.startswith("/GRD/"):
        raise ValueError("Unexpected archive source")
    return "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com"+url.path


def record(stac):
    props=stac["properties"]
    asset=stac["assets"]["vh"]["href"]
    return dict(product=asset.split("/")[-3],absolute_orbit=props["sat:absolute_orbit"],relative_orbit=props["sat:relative_orbit"],
                start=props["start_datetime"],end=props["end_datetime"],platform=props["platform"],orientation=props["sat:orbit_state"],
                vh=safe_url(asset),annotation=safe_url(asset).rsplit("measurement/",1)[0]+"annotation/iw-vh.xml",
                outline=stac["geometry"])


def acquire(day,sea=None,current=None,cache=None):
    if sea is None:
        sea=shape(read(footprint(day)/"water_ne.geojson")["features"][0]["geometry"])
    if current is None:
        public=read(ROOT/"teacher_cohort_overlap/measured_source.json")[day]["product"]
        current=reply(URL+"/collections/sentinel-1-grd/items/"+public.rsplit("_",1)[0]).json()
    cache=LOCAL if cache is None else cache
    base=record(current)
    src=datetime.fromisoformat(base["start"].replace("Z","+00:00"))
    groups=[]
    for cycle in range(1,7):
        base_time=src-timedelta(days=12*cycle)
        def iso(t):
            return t.strftime("%Y-%m-%dT%H:%M:%SZ")
        res=reply(URL+"/search",params=dict(collections="sentinel-1-grd",bbox=",".join(map(str,sea.bounds)),limit=100,
                                           datetime=iso(base_time-timedelta(minutes=4))+"/"+iso(base_time+timedelta(minutes=4)))).json()
        if len(res["features"])!=res["numberMatched"]:
            raise ValueError("Historical pass search truncated")
        candidates=[]
        for f in res["features"]:
            p=f["properties"]
            if (p["platform"]==base["platform"] and p["sat:relative_orbit"]==base["relative_orbit"] and
                p["sat:absolute_orbit"]==base["absolute_orbit"]-175*cycle and p["sat:orbit_state"]==base["orientation"] and
                p["sar:instrument_mode"]=="IW" and "VH" in p["sar:polarizations"] and "VH" in [x.upper() for x in f["assets"]]):
                r=record(f)
                if sea.intersects(shape(r["outline"])):candidates.append(r)
        if not candidates:continue
        parts=[]
        left=sea
        while candidates and left.area>sea.area*1e-10:
            sizes=[left.intersection(shape(c["outline"])).area for c in candidates]
            index=max(range(len(sizes)),key=lambda i:(sizes[i],candidates[i]["product"]))
            if sizes[index]<sea.area*1e-10:break
            item=candidates.pop(index)
            parts.append(item)
            left=left.difference(shape(item["outline"]))
        if parts:
            groups.append(dict(cycle=cycle,nominal_days_before=12*cycle,parts=parts,polygon_union_fraction=1-left.area/sea.area))
        if len(groups)==2:break
    if len(groups)!=2:raise ValueError("Two same-track historical overpasses not available")
    for group in groups:
        for p in group["parts"]:
            folder=cache/p["product"]
            folder.mkdir(parents=True,exist_ok=True)
            xml=folder/"vh.xml"
            if not xml.exists():write_atomic(xml,reply(p["annotation"]).content)
    return dict(current=base,cycles=groups)


def public_summary(inventory):
    report={}
    for d,row in inventory.items():
        report[d]=dict(platform=row["current"]["platform"],relative_orbit=row["current"]["relative_orbit"],
                       orientation=row["current"]["orientation"],historical_passes=[dict(days_before=g["nominal_days_before"],
                       absolute_orbit=g["parts"][0]["absolute_orbit"],slices=len(g["parts"]),polygon_coverage_fraction=g["polygon_union_fraction"],
                       source_products=[dict(identifier=p["product"],vh_measurement=p["vh"],native_annotation=p["annotation"]) for p in g["parts"]])
                       for g in row["cycles"]])
    save(OUT/"inventory.json",report)


if __name__=="__main__":
    LOCAL.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        inventory=dict(zip(DAYS,pool.map(acquire,DAYS)))
    save(LOCAL/"inventory.json",inventory)
    public_summary(inventory)
