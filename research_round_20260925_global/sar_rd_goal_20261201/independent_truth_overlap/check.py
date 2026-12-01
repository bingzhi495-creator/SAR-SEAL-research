"""Catalogue-only tests for coincidence between public baseline echoes and ship-label products."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession

RF="https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree?recursive=false&limit=1000"
MAPPING="https://raw.githubusercontent.com/DIUx-xView/SARFish/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv"
HF="https://huggingface.co/api/datasets/ConnorLuckettDSTG/SARFish/tree/aa7bb6c451baa2da5d282e224d9ee4f5e95631f5/"
LABEL_COPY="https://raw.githubusercontent.com/John-J-Tanner/Extract-SARFish-Data/9a06750051ab61ff0f8f86cf4317788295c8a909/Labels/"
SCENE_IDS="https://raw.githubusercontent.com/BloodAxe/xView3-The-First-Place-Solution/9a9600e7dfbaa24ff5a72c81061fbbbfed865847/xview3/scene_sizes.csv"
PRODUCT=re.compile(r"^(S1[ABCD])_(IW)_(?:SLC_|GRD[HMF]|RAW_)_[01]S([A-Z]{2})_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_[0-9A-F]{4}$")
ARRAY=re.compile(r"^(S1[ABCD])-(IW)-RAW-S-(VH|VV|HH|HV)-(\d{8}T\d{6})-(\d{8}T\d{6})-(\d{6})-([0-9A-F]{6})\.ZARR$")
POL={"DV":("VV","VH"),"DH":("HH","HV"),"SV":("VV",),"SH":("HH",)}


def request(url):
    for attempt in range(3):
        try:
            with PublicSession() as session:
                r=session.get(url,timeout=(10,50))
                r.raise_for_status()
                if r.links.get("next"):
                    raise ValueError("Truncated inventory")
                return r.content
        except OSError:
            if attempt==2:raise


def csv_names(url,cols):
    return pd.read_csv(BytesIO(request(url)),usecols=cols,dtype="string")


@dataclass(frozen=True)
class Observation:
    sat:str
    mode:str
    pol:tuple
    start:datetime
    stop:datetime
    orbit:int
    take:str

    @property
    def rel(self):
        bias={"S1A":73,"S1B":27,"S1C":172 if self.start<datetime(2026,6,24) else 99,"S1D":42}[self.sat]
        return (self.orbit-bias)%175+1


def parse(name,array=False):
    fields=(ARRAY if array else PRODUCT).fullmatch(name.upper())
    if not fields:
        raise ValueError("Unrecognized observation identifier")
    sat,mode,pol,begin,end,orbit,take=fields.groups()
    start,stop=(datetime.strptime(x,"%Y%m%dT%H%M%S") for x in (begin,end))
    if not start<stop:raise ValueError("Invalid time interval")
    return Observation(sat,mode,(pol,) if array else POL[pol],start,stop,int(orbit),take)


LEVELS=("same_start_UTC_date","same_date_and_satellite","same_satellite_and_relative_orbit_any_date",
        "same_date_satellite_and_relative_orbit","same_satellite_and_absolute_orbit","same_satellite_absolute_orbit_and_datatake",
        "same_satellite_absolute_orbit_datatake_positive_time_overlap","above_with_common_polarization_and_mode")


def matches(a,b):
    day=a.start.date()==b.start.date()
    sat=a.sat==b.sat
    rel=sat and a.rel==b.rel
    absolute=sat and a.orbit==b.orbit
    take=absolute and a.take==b.take
    timed=take and max(a.start,b.start)<min(a.stop,b.stop)
    return day,day and sat,rel,day and rel,absolute,take,timed,timed and a.mode==b.mode and bool(set(a.pol)&set(b.pol))


def check_pairs(raw,items):
    result={level:{"pairs":0,"rf_arrays":set(),"labelled_or_partition_products":set()} for level in LEVELS}
    for a_idx,a in enumerate(raw):
        for b_idx,b in enumerate(items):
            for level,yes in zip(LEVELS,matches(a,b)):
                if yes:
                    stat=result[level]
                    stat["pairs"]+=1
                    stat["rf_arrays"].add(a_idx)
                    stat["labelled_or_partition_products"].add(b_idx)
    # An independent set join for the strict condition and orbital-difference test
    # for the repeat track. The reference rosters only use S1A and S1B.
    assert {b.sat for b in items}<={"S1A","S1B"}
    orbital_pairs=[(a,b) for a in raw for b in items if a.sat==b.sat and (a.orbit-b.orbit)%175==0]
    assert len(orbital_pairs)==result[LEVELS[2]]["pairs"]
    keys={(a.sat,a.orbit,a.take) for a in raw}&{(b.sat,b.orbit,b.take) for b in items}
    timed=sum(min(a.stop,b.stop)>max(a.start,b.start) for k in keys for a in raw if (a.sat,a.orbit,a.take)==k
              for b in items if (b.sat,b.orbit,b.take)==k)
    assert timed==result[LEVELS[6]]["pairs"]
    return {k:{name:len(v) if isinstance(v,set) else v for name,v in s.items()} for k,s in result.items()}


def validate_catalogue(task):
    kind,split,expected=task
    folder=HF+kind+"/"+split+"?limit=1000"
    objects=json.loads(request(folder))
    products={Path(x["path"]).name.removesuffix(".SAFE.zip") for x in objects if x["path"].endswith(".SAFE.zip")}
    if products!=expected:
        raise ValueError("Official product tree inconsistent with crosswalk")
    record=dict(official_pinned_product_files=len(products))
    if split!="public":
        col=kind+"_product_identifier"
        if (kind,split)==("SLC","validation"):
            names=pd.read_csv(ROOT/"engineering_local/SLCvalidation.csv",usecols=[col],dtype="string")
        else:
            names=csv_names(LABEL_COPY+kind+"_"+split+".csv",[col])
        names=set(names[col].dropna())
        record.update(label_file_product_count=len(names),catalogued_without_row_in_label_file=len(products-names),
                      label_file_products_missing_from_catalogue=len(names-products))
        if names-products:
            raise ValueError("Label file lists uncatalogued product")
    return split+"_"+kind,record


def main():
    input_columns=["DATA_PARTITION","scene_id","GRD_product_identifier","SLC_product_identifier"]
    with ThreadPoolExecutor(3) as pool:
        rf=pool.submit(request,RF)
        official=pool.submit(csv_names,MAPPING,input_columns)
        original=pool.submit(csv_names,SCENE_IDS,["scene_id","split"])
        entries=json.loads(rf.result())
        rows=official.result()
        scene_ids=original.result()
    paths=[v["path"] for v in entries if v["path"].endswith(".zarr")]
    if len(paths)!=len(set(paths)) or len(paths)!=145:raise ValueError("Unexpected RFInject directory")
    raw=[parse(x,True) for x in paths]
    if rows.scene_id.duplicated().any() or scene_ids.scene_id.duplicated().any():
        raise ValueError("Unexpected repeated scene id")
    split={}
    tasks=[]
    unaccounted={}
    for p in ("train","validation","public"):
        subset=rows[rows.DATA_PARTITION==p]
        original_ids=set(scene_ids.loc[scene_ids.split==p,"scene_id"])
        if p!="public":
            unaccounted[p]=dict(xview3_ids=len(original_ids),mapped_ids=len(subset),unmapped_ids=len(original_ids-set(subset.scene_id)),
                                mapped_ids_absent_from_independent_original_scene_roster=len(set(subset.scene_id)-original_ids))
        goods={}
        for t in ("GRD","SLC"):
            prodlist=list(subset[t+"_product_identifier"])
            if len(prodlist)!=len(set(prodlist)):raise ValueError("Repeated product in scene crosswalk")
            groups=[parse(x) for x in prodlist]
            tasks.append((t,p,set(prodlist)))
            goods[t]=groups
        paired=sum(matches(g,s)[-1] for g,s in zip(goods["GRD"],goods["SLC"]))
        split[p]=dict(scene_pairs_registered=len(subset),source_GRD_SLC_same_acquisition=paired,
                      GRD=check_pairs(raw,goods["GRD"]),SLC=check_pairs(raw,goods["SLC"]))
    with ThreadPoolExecutor(3) as pool:
        inventory=dict(pool.map(validate_catalogue,tasks))
    # Positive control uses a checked focused product, outside the xView3 challenge.
    known=parse(json.loads((ROOT/"denmark_focused_control/source.json").read_text())["product"])
    matching=[a for a in raw if matches(a,known)[-1]]
    if len(matching)!=1:raise ValueError("Known Denmark RAW-to-GRD coincidence was not recovered")
    duration=(min(known.stop,matching[0].stop)-max(known.start,matching[0].start)).total_seconds()
    output=dict(rf_arrays=len(raw),rf_distinct_acquisition_names_without_polarization=len({(a.sat,a.start,a.stop,a.orbit,a.take) for a in raw}),
                rf_satellite_distribution=dict(Counter(a.sat for a in raw)),rf_year_distribution=dict(sorted(Counter(a.start.year for a in raw).items())),
                all_reference_dates_in_2020=all(x[17:21]=="2020" for x in rows.GRD_product_identifier),
                xview3_development_scene_roster=unaccounted,
                xview3_official_holdout_product_ids_unavailable_for_test=237,
                official_product_and_label_file_checks=inventory,by_partition=split,
                known_same_acquisition_positive_control=dict(known_GRD_products=1,coincident_RF_arrays=len(matching),
                    measured_channel_supported=True,positive_time_intersection_at_filename_second_resolution=duration,independent_detection_truth=False),
                scope="Time intervals are positive-length overlaps in filename UTC seconds. Same-track checks can span different years. One original training scene lacks a mapped sensor product; public leaderboard imagery does not confer public truth. No reference positions, classes, images or signal arrays used.")
    (HERE/"counts.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":main()
