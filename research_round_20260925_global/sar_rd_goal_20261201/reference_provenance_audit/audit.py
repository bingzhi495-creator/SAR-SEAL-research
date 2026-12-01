"""Aggregate only preselected public development references and compare label transfers."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import requests
from shapely.geometry import Point,shape
from shapely.prepared import prep

SLCTAB="https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv"
GRDTAB="https://raw.githubusercontent.com/John-J-Tanner/Extract-SARFish-Data/9a06750051ab61ff0f8f86cf4317788295c8a909/Labels/GRD_validation.csv"
HF="https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/resolve/aa7bb6c451baa2da5d282e224d9ee4f5e95631f5/"
DATE=re.compile(r"S1[AB]_IW_SLC__1SDV_(\d{8})T\d{6}")
FIELDS=("is_vessel","confidence","source")
SHORE="xView3_shoreline_distance_from_shore_km"
OTHER="global_shoreline_vector_distance_from_shore_km"

def read(p):
    return json.loads(p.read_bytes())

def table(path,ids):
    scenes=defaultdict(dict)
    sizes=Counter()
    with path.open(encoding="utf-8-sig",newline="") as f:
        header=next(csv.reader([next(f)]))
        assert header[:3]==["partition","product_type","scene_id"]
        for line in f:
            scene=line.split(",",3)[2]
            if scene not in ids:continue
            r=dict(zip(header,next(csv.reader([line]))))
            assert r["scene_id"]==scene and r["partition"]=="validation"
            events=scenes[scene]
            key=r["detect_id"]
            if key in events:
                assert all(events[key][k]==r[k] for k in (*FIELDS,"detect_lat","detect_lon"))
            else:events[key]=r
            sizes[scene]+=1
    assert set(scenes)==ids
    return scenes,sizes

def summary(events):
    cross=Counter()
    dist=Counter()
    boxes=Counter()
    for r in events.values():
        label=r["is_vessel"].lower() or "unknown"
        conf=r["confidence"].upper()
        cross[(label,conf,r["source"].lower())]+=1
        if label=="false":
            for key in [SHORE,OTHER]:dist[(conf,key)]+=int(float(r[key])<=2)
            boxes[conf]+=int(all(r[k] for k in ("top","left","bottom","right")))
    def total(allowed):
        return {label:sum(n for (a,b,c),n in cross.items() if a==label and b in allowed) for label in ("true","false","unknown")}
    simple=lambda x:{"|".join(k):n for k,n in sorted(x.items())}
    return dict(events=len(events),source_by_class_and_confidence=simple(cross),
                HIGH=total({"HIGH"}),HIGH_MEDIUM=total({"HIGH","MEDIUM"}),
                nonvessel_shore_le2_by_definition=simple(dist),nonvessel_complete_box=boxes)

def compare(s,g):
    keys=set(s)&set(g)
    def shore_test(r):
        return float(r[SHORE])<=2
    nonvessel=[i for i in keys if s[i]["is_vessel"].lower()=="false" and s[i]["confidence"].upper()=="HIGH"]
    return dict(SLC=len(s),GRD=len(g),shared=len(keys),only_SLC=len(s.keys()-g.keys()),only_GRD=len(g.keys()-s.keys()),
                shared_differences={k:sum(s[i][k].strip().lower()!=g[i][k].strip().lower() for i in keys) for k in FIELDS},
                shared_xView3_shoreline_km_numeric_discrepancies=sum(abs(float(s[i][SHORE])-float(g[i][SHORE]))>1e-8 for i in keys),
                shared_xView3_shoreline_2km_membership_discrepancies=sum(shore_test(s[i])!=shore_test(g[i]) for i in keys),
                high_nonvessel_at_most_2km=dict(SLC=sum(shore_test(s[i]) for i in nonvessel),
                                                 GRD=sum(shore_test(g[i]) for i in nonvessel)))

def water_by_day(root):
    bases={"20200719":root/"third_development_footprint/additional/20200719/private",
           "20200724":root/"later_acquisitions/20200724/private"}
    water={}
    for date,base in bases.items():
        f,=read(base/"water_ne.geojson")["features"]
        water[f["properties"]["product"]]=(date,prep(shape(f["geometry"])),f["properties"]["area_km2"])
    return water

def source(cache,name,url):
    p=cache/name
    if not p.is_file():
        r=requests.get(url,timeout=(10,45));r.raise_for_status()
        tmp=p.with_suffix(".part");tmp.write_bytes(r.content);tmp.replace(p)
    return p

def probe(path):
    with requests.get(HF+path,headers={"Range":"bytes=0-15","Accept-Encoding":"identity"},
                      params={"archive_probe":"sixteen_bytes"},timeout=(10,20),stream=True) as r:
        if r.status_code!=206:return {"http":r.status_code,"actual_zip_header":False}
        good=r.headers.get("Content-Range","").startswith("bytes 0-15/") and next(r.iter_content(16),b"").startswith(b"PK\x03\x04")
        return {"http":r.status_code,"actual_zip_header":good}

def run(root,cache,out):
    water=water_by_day(root)
    with (root/"engineering_local/mapping.csv").open(encoding="utf-8-sig") as f:
        mapping={r["scene_id"]:r for r in csv.DictReader(f) if r["DATA_PARTITION"]=="validation"}
    with (root/"denmark_sar_teacher/private/model/folds.csv").open(encoding="utf-8-sig") as f:
        folds={r["scene_id"]:int(r["fold"]) for r in csv.DictReader(f)}
    excluded=set()
    for doc in ("source_coverage_summary.json","source_event_map_summary.json","external_focused_objects/admission.json"):
        excluded.update(DATE.findall(json.dumps(read(root/doc))))
    dates={k:DATE.match(r["SLC_product_identifier"])[1] for k,r in mapping.items()}
    early={k for k,d in dates.items() if d<"20200401" and d not in excluded}
    known={k for k,r in mapping.items() if r["SLC_product_identifier"] in water}
    assert len(mapping)==50 and len(known)==2 and len({dates[k] for k in early})==len(early)
    slc_file=source(cache,"SLC_validation_upstream.csv",SLCTAB)
    grd_file=source(cache,"GRD_validation.csv",GRDTAB)
    S,sizes=table(slc_file,known|early)
    G,_=table(grd_file,known|early)
    results={}
    for k in sorted(known|early):
        m=mapping[k];s=S[k];g=G[k];p=m["SLC_product_identifier"]
        result=dict(original_partition=m["DATA_PARTITION"],SLC_repeat_swath_rows=sizes[k]-len(s),
                    full_scene_reference_transfer=compare(s,g),whole_SLC_scene=summary(s),
                    focused_R34_internal_fold=folds[k],included_in_focused_R34_fit=folds[k]!=77)
        if k in known:
            _,region,area=water[p]
            def inside(tab):
                return {i:r for i,r in tab.items() if region.covers(Point(float(r["detect_lon"]),float(r["detect_lat"])))}
            s,g=inside(s),inside(g)
            result.update(existing_water_km2=area,existing_water_reference_transfer=compare(s,g),existing_water=summary(s))
        else:
            result["archive_16byte_probes"]={kind:probe(kind+"/validation/"+m[kind+"_product_identifier"]+".SAFE.zip")
                                             for kind in ("GRD","SLC")}
        results[dates[k]]=result
    report=dict(early_selection="Original validation before April 2020, with all OpenSAR and earlier 13 source-focused acquisitions excluded by UTC day",
                primary_SLC_label_source=SLCTAB,public_GRD_label_transfer_copy=GRDTAB,
                checksums={p.name:sha256(p.read_bytes()).hexdigest() for p in (slc_file,grd_file)},
                prove_complete_census=False,raw_annotation_vote_disagreement_rate=None,scenes=dict(sorted(results.items())))
    (out/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--study",type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--cache",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args();run(a.study.resolve(),a.cache.resolve(),a.output.resolve())
