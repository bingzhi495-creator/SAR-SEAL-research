"""Compare Fujian manual scene metadata to the original open Sentinel-1 parents."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path
import re
import runpy

from shapely.geometry import shape


HERE=Path(__file__).resolve().parent
REPO="https://api.figshare.com/v2/articles/32113534"
CAT="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
WORK="https://www.mdpi.com/2072-4292/18/14/2378#table_body_display_remotesensing-18-02378-t001"
NAMES=(
    "S2A_MSIL1C_20250429T024141_N0511_R089_T50RQP_20250429T051609",
    "S2B_MSIL1C_20250323T023529_N0511_R089_T50RQP_20250323T041902",
    "S2A_MSIL1C_20241128T024031_N0511_R089_T50RQP_20241128T035311",
    "S2B_MSIL1C_20251108T023819_N0511_R089_T50RPN_20251108T042033",
    "S2B_MSIL1C_20250512T023529_N0511_R089_T50RPN_20250512T041855",
    "S2A_MSIL1C_20250429T024141_N0511_R089_T50RPN_20250429T051609",
    "S2B_MSIL1C_20250323T023529_N0511_R089_T50RPN_20250323T041902",
    "S2A_MSIL1C_20240721T023551_N0510_R089_T50RPN_20240721T044152",
    "S2B_MSIL1C_20240517T023529_N0510_R089_T50RPN_20240517T042934",
    "S2B_MSIL1C_20251108T023819_N0511_R089_T50QNM_20251108T042033",
    "S2A_MSIL1C_20250916T024141_N0511_R089_T50QNM_20250916T064551",
    "S2B_MSIL1C_20250323T023529_N0511_R089_T50QNM_20250323T041902",
    "S2A_MSIL1C_20241128T024031_N0511_R089_T50QNM_20241128T043247",
    "S2B_MSIL1C_20240118T024029_N0510_R089_T50QNM_20240118T035231",
)


def main(cache):
    s=runpy.run_path(str(HERE/"study.py"))
    registry=runpy.run_path(str(s["REGISTRY"]))
    sensors={k:(g,*[registry["utc"](v) for v in registry["parse"](k)[1:]]) for k,g in registry["registry"](cache).items()}
    fig,receipt=s["get"](REPO,95_000)
    exacts=[]
    lacking=[]
    def check(name):
        param={"$filter":f"Name eq '{name}.SAFE'","$select":"Name,GeoFootprint,ContentDate","$top":"2"}
        j,r=s["get"](CAT,55_000,param)
        hits=j["value"]
        if any(x["Name"]!=name+".SAFE" for x in hits) or len(hits)>1:
            raise ValueError("Ambiguous official item")
        if not hits:
            return dict(name=name,receipt=r)
        item,=hits
        geo=shape(item["GeoFootprint"])
        a,b=(s["utc"](item["ContentDate"][k]) for k in ("Start","End"))
        geographic=[k for k,(g,_,_) in sensors.items() if geo.intersection(g).area>0]
        lag=[max(0,(a-last).total_seconds(),(first-b).total_seconds()) for k,(g,first,last) in sensors.items() if k in geographic]
        joint=[k for k,(g,first,last) in sensors.items() if k in geographic and s["fit_time"](a,b,first,last)]
        return dict(name=name,receipt=r,time=[s["iso"](a),s["iso"](b)],near_time_with_positive_parent_overlap=joint,
                    geographic_parent_matches=len(geographic),nearest_geo_only_time_lag_seconds=min(lag) if lag else None)
    with ThreadPoolExecutor(5) as pool:
        for row in pool.map(check,NAMES):
            (exacts if "time" in row else lacking).append(row)
    all_tokens={registry["parse"](k)[1][:8] for k in sensors}
    named_same_utc={d for n in NAMES for d in [re.search(r"\d{8}T\d{6}",n)[0][:8]] if d in all_tokens}
    file_ext=Counter(Path(obj["name"]).suffix.lower() for obj in fig["files"])
    print("Fujian:",len(exacts),len(lacking),file_ext,
           [(q["name"].split("_")[2],q["geographic_parent_matches"],q["nearest_geo_only_time_lag_seconds"])
            for q in exacts if q["geographic_parent_matches"]],flush=True)
    s["save"]("fujian_manual.json",dict(work=WORK,source_figure_table_1_contains_14_names=True,raw_known_parents=len(sensors),
             same_utc_name_dates=sorted(named_same_utc),archive_metadata=receipt,public_file_count=len(fig["files"]),
             public_file_total_bytes=sum(f["size"] for f in fig["files"]),
             public_file_suffix_counts=dict(file_ext),all_public_file_names=[f["name"] for f in fig["files"]],
             label_or_imagery_objects_read=0,officially_located=exacts,not_found_exact=lacking))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    main(p.parse_args().cache)
