"""Cross-check source parent products without accessing any confirmation data or per-ship records."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime,timedelta
import json
from pathlib import Path
import re
import struct
import sys

from shapely.geometry import shape

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY))
from acquire_positive import PublicSession,write_atomic
BASE="https://opensar.sjtu.edu.cn/openSAR/"
CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
NAME=re.compile(r"(S1[AB])_IW_(GRDH|SLC_)_1SDV_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_([0-9A-F]{4})")


def get(url,**kwargs):
    with PublicSession() as s:
        for t in range(3):
            try:
                r=s.get(url,timeout=(8,40),**kwargs)
                r.raise_for_status()
                return r
            except OSError:
                if t==2:raise


def central(cache,stem):
    url=BASE+stem+".zip"
    def chunk(span,key):
        r=get(url,headers={"Range":"bytes="+span,"Accept-Encoding":"identity"},params={"registry":key})
        assert r.status_code==206
        return r
    tail=chunk("-22","eocd")
    signature,disk0,disk1,on_disk,total,size,offset,comment=struct.unpack("<4s4H2IH",tail.content)
    assert signature==b"PK\x05\x06" and disk0==disk1==comment==0 and on_disk==total
    archive_size=int(tail.headers["Content-Range"].split("/")[-1])
    assert offset+size+22==archive_size
    stored=cache/(stem+".central")
    # Always validate the critical directory range against the original host.
    response=chunk(f"{offset}-{offset+size-1}","parent_product_names")
    body=response.content
    assert response.headers["Content-Range"]==f"bytes {offset}-{offset+size-1}/{archive_size}" and len(body)==size
    if stored.is_file():assert stored.read_bytes()==body
    else:write_atomic(stored,body)
    parents=set();n=pos=0
    while pos<size:
        assert body[pos:pos+4]==b"PK\x01\x02"
        ls,extra,note=struct.unpack_from("<HHH",body,pos+28)
        filename=body[pos+46:pos+46+ls].decode("ascii",errors="replace")
        parents.update(m.group() for m in NAME.finditer(filename))
        n+=1;pos+=46+ls+extra+note
    assert n==total and pos==size
    return parents,dict(directory_entries=n,directory_bytes=size,distinct_parent_products=len(parents))


def stamp(s):return datetime.strptime(s,"%Y%m%dT%H%M%S")


def fields(name):
    m=NAME.fullmatch(name);assert m
    sat,level,s,e,orbit,take,code=m.groups()
    return sat,stamp(s),stamp(e),int(orbit),take


def catalogue(name,cache):
    sat,b,_,_,_=fields(name)
    time=lambda d:d.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    filt=(f"Collection/Name eq 'SENTINEL-1' and (startswith(Name,'{sat}_IW_GRDH_1SDV_') or "
          f"startswith(Name,'{sat}_IW_SLC__1SDV_')) and ContentDate/Start ge {time(b-timedelta(seconds=35))} "
          f"and ContentDate/Start lt {time(b+timedelta(seconds=35))}")
    cf=cache/(name+"_cdse.json")
    if not cf.exists():
        res=get(CDSE,params={"$filter":filt,"$select":"Name,ContentDate,GeoFootprint","$top":1000}).json()
        assert "@odata.nextLink" not in res
        write_atomic(cf,json.dumps(res,allow_nan=False).encode())
    res=json.loads(cf.read_bytes())
    records={r["Name"].removesuffix(".SAFE"):r for r in res["value"] if NAME.fullmatch(r["Name"].removesuffix(".SAFE"))}
    if name not in records:return dict(exact_original=False,near_grds=[],sensitivity_grds=[])
    parent=records[name]
    poly=shape(parent["GeoFootprint"])
    platform,start,end,orbit,take=fields(name)
    matched=[];sensitivity=[]
    for rg,r in records.items():
        if "_GRDH_" not in rg:continue
        ps,s,e,o,t=fields(rg)
        if (ps,o,t)!=(platform,orbit,take):continue
        overlap=(min(end,e)-max(start,s)).total_seconds()
        fraction=overlap/max((end-start).total_seconds(),(e-s).total_seconds())
        g=shape(r["GeoFootprint"])
        iou=poly.intersection(g).area/poly.union(g).area
        rec=dict(product=rg,temporal_overlap_fraction=fraction,geographic_iou=iou)
        if fraction>=.8 and iou>=.9:matched.append(rec)
        if fraction>=.8 and iou>=.85:sensitivity.append(rec)
    return dict(exact_original=True,near_grds=matched,sensitivity_grds=sensitivity)


def orbit_rel(sat,orbit):
    return ((orbit-{"S1A":73,"S1B":27}[sat])%175)+1


def screen(source,target):
    stats=Counter()
    for a in source:
        p,s,e,o,t=fields(a)
        for name,q,rs,re_,ro,rt in target:
            same_pair=(p,o)==(q,ro)
            stats["pairs"]+=1
            stats["same_UTC_day"]+=s.date()==rs.date()
            stats["same_satellite_and_relative_orbit"]+=p==q and orbit_rel(p,o)==orbit_rel(q,ro)
            stats["same_satellite_and_absolute_orbit"]+=same_pair
            stats["same_absolute_orbit_datatake_and_intersecting_time"]+=same_pair and t==rt and max(s,rs)<min(e,re_)
            stats["same_complete_product_name"]+=a==name
    out=dict(source_products=len(source),target_products=len(target),**stats)
    if not all(r[0] for r in target):out["same_complete_product_name"]=None
    return out


def run(cache,ossdd):
    cache.mkdir(exist_ok=True,parents=True)
    bins=("OpenSARShip_1","OpenSARShip_2","OpenSARShip_original_zip")
    with ThreadPoolExecutor(3) as pool:archives=dict(zip(bins,pool.map(lambda x:central(cache,x),bins)))
    orig,other,both=[archives[k][0] for k in bins]
    assert len(orig)==41 and len(other)==38 and orig.isdisjoint(other) and orig|other==both
    with ThreadPoolExecutor(5) as pool:cdse=dict(zip(sorted(orig),pool.map(lambda n:catalogue(n,cache),sorted(orig))))
    cat=json.loads((STUDY/"ossdd_source/catalogue.json").read_bytes())["prefixes"]
    admitted=json.loads((STUDY/"ossdd_source/admission.json").read_bytes())
    splits=defaultdict(set)
    with (ossdd/"metadata.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):splits[r["file_name"].split("_")[0]].add(r["split"])
    assert set(splits)==set(cat)
    seen=Counter()
    for path in (ossdd/"Chip_VH").glob("Chip_VH_*.tif"):
        chip=path.stem.removeprefix("Chip_VH_")
        assert (ossdd/"Chip_VV"/f"Chip_VV_{chip}.tif").is_file()
        with (ossdd/"Metadata_aabb"/f"Metadata_aabb_{chip}.txt").open("rb") as f:
            label_count=int(f.readline(128).split()[0])
        assert label_count>0
        seen[chip.split("_")[0]]+=1
    assert sum(seen.values())==admitted["retained_tiles"] and len(seen)==14
    short={code:sorted(n for n in orig if n.endswith("_"+code.upper())) for code in cat}
    summary={}
    for code,parent in short.items():
        near=cdse[parent[0]]["near_grds"] if len(parent)==1 else []
        summary[code]=dict(author_original=parent,catalogue_agrees=bool(set(parent)&set(cat[code]["products"])),
                           exact_original_at_copernicus=cdse[parent[0]]["exact_original"] if len(parent)==1 else None,
                           independently_matched_GRDH=[m["product"] for m in near],in_source_protocol=code in seen)
    selected={short[c][0] for c in seen}
    assert all(len(short[c])==1 and short[c]==cat[c]["products"] and splits[c]=={"train"} for c in seen)
    train_dates=set(admitted["class_counts"]["train"]["dates"])
    held_dates=set(admitted["class_counts"]["holdout"]["dates"])
    train={n for n in selected if fields(n)[1].strftime("%Y%m%d") in train_dates}
    held={n for n in selected if fields(n)[1].strftime("%Y%m%d") in held_dates}
    assert train|held==selected and train.isdisjoint(held) and train_dates.isdisjoint(held_dates)
    scenes=json.loads((STUDY/"teacher_split_audit/overlap.json").read_bytes())["scenes"]
    by={k:[(r["slc_product"],*fields(r["slc_product"])) for r in scenes.values() if r["published_rd_split"] in values]
        for k,values in (("OpenSAR_all",{"train","val","test"}),("OpenSAR_confirmation",{"test"}))}
    by["all_public_RFInject"]=[]
    for r in csv.DictReader((STUDY/"independent_pass_inventory/inventory.csv").open(encoding="utf8")):
        seg=r["official_echo_collection"][:-5].upper().split("-")
        by["all_public_RFInject"].append(("",seg[0],stamp(seg[5]),stamp(seg[6]),int(seg[7]),seg[8]))
    assert len(by["all_public_RFInject"])==145 and len(by["OpenSAR_confirmation"])==3
    both_dates=sorted({fields(n)[1].strftime("%Y%m%d") for n in orig})
    chosen_grds={a["product"] for n in selected for a in cdse[n]["near_grds"]}
    strict_parent_count=sum(len(cdse[n]["near_grds"])==1 for n in selected)
    source_passes=lambda ns:len({(fields(n)[0],*fields(n)[3:]) for n in ns})
    joined={n:sorted(p for p in selected if any(m["product"]==n for m in cdse[p]["near_grds"])) for n in chosen_grds}
    report=dict(archives={k:archives[k][1] for k in bins},
        first_archive_original_GRDH=sum("_GRDH_" in n for n in orig),first_archive_original_SLC=sum("_SLC_" in n for n in orig),
        first_archive_min_max_date=[both_dates[0],both_dates[-1]],exact_source_names_at_copernicus=sum(r["exact_original"] for r in cdse.values()),
        unique_same_acquisition_GRDH=sum(len(r["near_grds"])==1 for r in cdse.values()),
        unique_same_acquisition_GRDH_if_geographic_iou_085=sum(len(r["sensitivity_grds"])==1 for r in cdse.values()),
        all_release_prefixes=len(cat),unique_matched_upstream_prefixes=sum(len(v)==1 for v in short.values()),
        other_archive_matched_OSSDD_prefixes=sum(any(n.endswith("_"+k.upper()) for n in other) for k in cat),
        upstream_original_names_without_exact_OSSDD_release_code=sorted(n for n in orig if n.split("_")[-1].lower() not in cat),
        exact_author_CMR_product_intersection=sum(r["catalogue_agrees"] for r in summary.values()),
        selected_parent_counts=dict(all=len(selected),train=len(train),source_date_holdout=len(held),corresponding_GRDH=len(chosen_grds)),
        selected_original_level=dict(GRDH=sum("_GRDH_" in n for n in selected),SLC=sum("_SLC_" in n for n in selected)),
        selected_unique_satellite_absolute_orbit_datatakes=dict(all=source_passes(selected),train=source_passes(train),source_date_holdout=source_passes(held)),
        selected_parents_with_unique_GRDH=strict_parent_count,
        selected_parents_with_unique_GRDH_if_geographic_iou_085=sum(len(cdse[n]["sensitivity_grds"])==1 for n in selected),
        same_strict_GRDH_shared_by_original_products=[dict(GRDH=n,parents=ps) for n,ps in joined.items() if len(ps)>1],
        selected_archived_annotated_chips=sum(seen.values()),selected_date_groups=dict(train=sorted(train_dates),source_holdout=sorted(held_dates)),
        date_and_parent_screen={k:screen(selected,v) for k,v in by.items()},
        conservative_all_41_originals_date_and_parent_screen={k:screen(orig,v) for k,v in by.items()},
        source_train_vs_source_date_holdout=screen(train,[(n,*fields(n)) for n in held]),
        GRDH_candidates_having_unresolved_OSSDD_short_code=sorted(n for n in {a["product"] for r in cdse.values() for a in r["near_grds"]}
              if n.split("_")[-1].lower() in {c for c,p in short.items() if not p}),
        source_product_registry=summary,
        scope="Author parent-product archive and second official catalogue. Released OSSDD chip names are short and do not themselves prove individual chip-to-product binding.")
    write_atomic(HERE/"registry.json",(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,required=True);ap.add_argument("--ossdd-cache",type=Path,required=True)
    args=ap.parse_args();run(args.cache,args.ossdd_cache)
