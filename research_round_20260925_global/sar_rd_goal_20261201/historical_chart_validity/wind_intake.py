"""Acquire versioned authors' North Sea validation layers and event labels."""
import argparse
import hashlib
import json
from pathlib import Path
import requests

RECORDS = {
    "5933967": ["gt_2016Q3-2021Q1_nsb.geojson","gt_2019Q4_nsb.geojson","gt_2021Q2_nsb.geojson",
                "gt_nsb_gridded.geojson"],
    "18735421": ["swath_profile_time_series_validation.parquet","DeepOWT_locations_quarterly_labels.parquet"],
}


def fetch(cache,out):
    with requests.Session() as s:
        s.auth=lambda req:req
        stats={}
        for record,names in RECORDS.items():
            url="https://zenodo.org/api/records/"+record
            r=s.get(url,timeout=30)
            r.raise_for_status()
            meta=r.json()
            assert meta["metadata"]["license"]["id"]=="cc-by-4.0"
            files={f["key"]:f for f in meta["files"]}
            group={"released":meta["metadata"]["publication_date"],"licence":"CC BY 4.0","files":{}}
            for name in names:
                f=files[name]
                path=cache/name
                if not path.exists():
                    r=s.get(f["links"]["self"],timeout=90)
                    r.raise_for_status()
                    path.write_bytes(r.content)
                raw=path.read_bytes()
                assert "md5:"+hashlib.md5(raw).hexdigest()==f["checksum"]
                group["files"][name]={"md5":f["checksum"],"bytes":len(raw),"url":f["links"]["self"]}
            stats[record]=group
        table="https://essd.copernicus.org/articles/14/4251/2022/essd-14-4251-2022-t01.xlsx"
        path=cache/"official_table1.xlsx"
        if not path.exists():
            r=s.get(table,timeout=45)
            r.raise_for_status()
            path.write_bytes(r.content)
        stats["published_table_1"]={"url":table,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    out.write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    fetch(args.cache,args.out)
