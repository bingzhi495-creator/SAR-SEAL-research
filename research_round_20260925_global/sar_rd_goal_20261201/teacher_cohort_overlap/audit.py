"""Check the competition model's actual training-scene overlap and anonymous source GRD inventory."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession

DAYS=("20200706","20200719","20200724","20200824","20200910")
HOST="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"


def probe(url):
    with PublicSession() as session:
        resp=session.get(url,headers={"Range":"bytes=0-15"},params={"study":"paired-teacher"},timeout=(12,35))
        resp.raise_for_status()
        if resp.status_code!=206 or len(resp.content)!=16 or not resp.headers["Content-Range"].startswith("bytes 0-15/"):
            raise ValueError("Incomplete ranged file check")
        if not resp.content.startswith((b"II",b"MM")):
            raise ValueError("Expected a TIFF header")
        return int(resp.headers["Content-Range"].split("/")[-1])


def run():
    teacher=ROOT/"denmark_sar_teacher/private/model"
    with (teacher/"folds.csv").open() as stream:
        folds={v["scene_id"]:int(v["fold"]) for v in csv.DictReader(stream)}
    if len(folds)!=50 or Counter(folds.values())[77]!=5:
        raise ValueError("Unexpected pinned fold roster")
    with (ROOT/"engineering_local/mapping.csv").open(encoding="utf-8-sig") as stream:
        maps={r["scene_id"]:r for r in csv.DictReader(stream)}
    cohorts={}
    for day in DAYS:
        base=(ROOT/"third_development_footprint/additional" if day in DAYS[:2] else ROOT/"later_acquisitions")/day/"private"
        with (base/"source.csv").open(encoding="utf-8-sig") as stream:
            ids={(r["scene_id"],r["SLC_product_identifier"]) for r in csv.DictReader(stream)}
        (source_id,slc),=ids
        row=maps[source_id]
        if row["SLC_product_identifier"]!=slc:
            raise ValueError("Acquisition mapping changed")
        grd=row["GRD_product_identifier"]
        cohort=dict(competition_fold=folds[source_id],used_in_single_model_fit=folds[source_id]!=77,
                    source_level="Sentinel-1 GRD; raw DN and annotation before xView3 preprocessing")
        if folds[source_id]==77:
            start=grd.split("_")[4]
            if start[:8]!=day:
                raise ValueError("Unexpected GRD/SLC date")
            prefix=f"GRD/{day[:4]}/{int(day[4:6])}/{int(day[6:8])}/IW/DV/{grd}/"
            with PublicSession() as s:
                listing=s.get(HOST,params={"list-type":2,"prefix":prefix,"max-keys":200},timeout=30)
                listing.raise_for_status()
                obj=ET.fromstring(listing.content)
            paths={node.findtext("{*}Key").removeprefix(prefix) for node in obj.findall("{*}Contents")}
            needed=["manifest.safe"]+[f"measurement/iw-{pol}.tiff" for pol in ("vv","vh")]
            for pol in ("vv","vh"):
                needed += [f"annotation/iw-{pol}.xml",f"annotation/calibration/calibration-iw-{pol}.xml",f"annotation/calibration/noise-iw-{pol}.xml"]
            missing=sorted(set(needed)-paths)
            if missing:
                raise ValueError("Missing source files: "+str(missing))
            with ThreadPoolExecutor(2) as worker:
                sizes=list(worker.map(probe,[HOST+prefix+v for v in needed[1:3]]))
            cohort.update(product=grd,public_archive_prefix=HOST+prefix,required_manifest_measurements_annotations_present=len(needed),
                          actual_tiff_range_read=True,measurement_bytes=dict(vv=sizes[0],vh=sizes[1]))
        cohorts[day]=cohort
    out=dict(source_weight="val_only_TimmUnet_resnet34_77_xview",source_training_scenes=45,
             source_internal_holdout=5,dates=cohorts,source_weight_scoring_on_these_dates=None)
    (HERE/"audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
