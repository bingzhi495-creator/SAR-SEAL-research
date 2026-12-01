"""Count historical VMS measurement times against registered source footprints. Output aggregates only."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from shapely import make_valid,points,covers
from shapely.geometry import shape
from shapely.ops import unary_union

from extract import DAYS,HERE,observed
from vms_sources import BASE,DOC,LICENSE,links

spec=importlib.util.spec_from_file_location("source_zones",HERE.parent/"north_atlantic_source_check/coverage.py")
ge=importlib.util.module_from_spec(spec);spec.loader.exec_module(ge)


def domains(project,data):
    cache=data/"independent_pass_inventory/catalog_cache"
    records=list(csv.DictReader((project/"independent_pass_inventory/inventory.csv").open(encoding="utf8")))
    sources={}
    for path in cache.glob("cmr*.json"):sources.update(json.loads(path.read_bytes()))
    sea=unary_union([make_valid(shape(f["geometry"])).intersection(ge.REGIONS["northern"])
                     for f in json.loads((cache/"ocean.json").read_bytes())["features"]])
    zone_path=data/"north_atlantic_source_check/zones.geojson"
    zone,=[make_valid(shape(z["geometry"])) for z in json.loads(zone_path.read_bytes())["features"]
           if z["properties"]["mrgid"]==ge.ZONES["norway"]]
    prior=json.loads((HERE.parent/"north_atlantic_source_check/coverage.json").read_bytes())
    previous={x["day"]:x["zone_overlap_km2"]["norway"] for x in prior["intersecting_products"]}
    areas={}
    for d in DAYS:
        r,=[r for r in records if r["date_utc"]==d]
        name=r["official_echo_collection"]
        cand=[v for k,v in sources.items() if ge.product_match(k,name)]
        if cand:
            v,=cand
            poly=ge.rings(v["points"])
        else:
            src,=cache.glob("cdse_"+name.split("-")[5].upper()+".json")
            v,=[v for v in json.loads(src.read_bytes())["value"] if ge.product_match(v["Name"],name)]
            poly=ge.rings(v["GeoFootprint"]["coordinates"])
        water=poly.intersection(sea)
        jurisdiction=water.intersection(zone)
        assert abs(ge.projected_km2(jurisdiction)-previous[d])<.00051
        areas[d]={"parent_water":water,"norway_water":jurisdiction}
    return areas


def classified(role):
    if role.startswith("Fiskefart") or role=="Taretråler":return "fishing_and_harvest"
    if role=="Forskningsskip":return "research_vessel"
    return "other_unclassified"


def counts(t,lon,lat,id,inside,t0,t1,mid):
    ans={}
    conflicts=0
    for key in np.unique(id):
        if not key:continue
        ix=np.flatnonzero(id==key)
        times=t[ix]
        clean=[]
        for sec in np.unique(times):
            jj=ix[times==sec]
            if np.ptp(lon[jj])>1e-12 or np.ptp(lat[jj])>1e-12:
                conflicts+=1
            else:clean.append(jj[0])
        ix=np.array(clean,dtype=int)
        times=t[ix]
        in_area=inside[ix]
        counter=Counter()
        for tag,sel in (("during_product_utc",(times>=t0)&(times<=t1)),("within_30s",abs(times-mid)<=30),
                        ("exact_midpoint",abs(times-mid)<1e-9),("within_5min",abs(times-mid)<=300)):
            counter["observed_"+tag]=int(np.any(sel&in_area))
        before=ix[times<mid];after=ix[times>mid]
        if len(before) and len(after):
            b=before[np.argmax(t[before])];a=after[np.argmin(t[after])]
            for s in (30,300,1800,3900):
                if mid-t[b]<=s and t[a]-mid<=s and inside[b] and inside[a]:
                    counter["bracket_"+str(s)+"s_each_side"]=1
        for k,v in counter.items():ans[k]=ans.get(k,0)+v
    for s in (30,300,1800,3900):ans.setdefault("bracket_"+str(s)+"s_each_side",0)
    for k in ("observed_during_product_utc","observed_within_30s","observed_exact_midpoint","observed_within_5min"):ans.setdefault(k,0)
    return dict(unique_platforms=ans,conflicting_same_time_positions=conflicts,
                unkeyed_rows_during_product_utc=int(np.count_nonzero((id=="")&inside&(t>=t0)&(t<=t1))),
                observed_rows_during_product_utc=int(np.count_nonzero(inside&(t>=t0)&(t<=t1))))


def run(project,data,partial=False):
    dom=domains(project,data);stamps=observed(project)
    orig=links()
    rows={}
    for day in DAYS:
        path=data/HERE.name/(day+"_sample.npz")
        if partial and not path.exists():continue
        with np.load(path) as z:
            t,lon,lat,ids,role=[z[k] for k in ("utc","lon","lat","token","role")]
        base=datetime.fromisoformat(day)
        t0,t1,mid=[(s-base).total_seconds() for s in stamps[day]]
        cls=np.array([classified(r) for r in role])
        sel=cls!="other_unclassified"
        dayinfo=json.loads((data/HERE.name/(day[:4]+"_intake.json")).read_bytes())[day]
        by_area={}
        for key,poly in dom[day].items():
            inside=covers(poly,points(lon,lat))
            by_area[key]={scope:counts(t[use],lon[use],lat[use],ids[use],inside[use],t0,t1,mid)
                          for scope,use in (("all_recognized_civilian",sel),("fishing_and_harvest",cls=="fishing_and_harvest"),
                                            ("research_vessel",cls=="research_vessel"))}
        rows[day]=dict(product_utc=[t.isoformat()+"Z" for t in stamps[day][:2]],midpoint_utc=stamps[day][2].isoformat()+"Z",
                       day_intake=dayinfo,rows_in_65min_window=len(t),utc_seconds_off_minute_in_65min=int(np.count_nonzero(t%60!=0)),
                       eligible_civilian_rows_in_65min=int(sel.sum()),by_area=by_area,
                       area_km2={k:ge.projected_km2(v) for k,v in dom[day].items()})
        p=by_area["norway_water"]["all_recognized_civilian"]["unique_platforms"]
        print(day,{k:v for k,v in p.items() if v},flush=True)
    out=dict(data_source="Kilde: Fiskeridirektoratet",official=BASE,documentation=DOC,license=LICENSE,
             annual_urls={str(y):u for y,u in orig.items()},by_date=rows,completed_year_members=sorted(set(d[:4] for d in rows)),
             reference_only=True,scoreable_burst_confirmed=None,new_complete_identity_area_km2=0.0,actual_false_alarm_density=None)
    if not partial or len(rows)==4:
        (HERE/"vms_results.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    p.add_argument("--partial",action="store_true");a=p.parse_args();run(a.project,a.data,a.partial)
