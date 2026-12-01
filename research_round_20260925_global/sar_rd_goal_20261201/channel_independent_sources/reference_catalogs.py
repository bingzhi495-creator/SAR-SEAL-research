"""Audit independent public reference catalogs at acquisition level without exporting records."""
import argparse
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import sys
from xml.etree import ElementTree as ET
import zipfile

import pyarrow.parquet as pq
from shapely.geometry import shape
from shapely.ops import unary_union
from archives import STUDY, cached, fetch, write_atomic, zen_record

sys.path.insert(0,str(STUDY/"alternative_reference_coverage"))
from coverage import footprints

NAME=re.compile(r"(S1[AB])_IW_GRDH_1S[A-Z]{2}_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_([0-9A-F]{4})")
REL={"S1A":73,"S1B":27}
def orbit(a):
    return (int(a[3])-REL[a[0]])%175+1

def compare(radar,focus):
    focus=sorted(set(focus))
    pairs=[(r,f) for r in radar for f in focus]
    tests={
        "same_UTC_start_day":lambda r,f:r[1][:8]==f[1][:8],
        "same_satellite_day":lambda r,f:r[0]==f[0] and r[1][:8]==f[1][:8],
        "same_satellite_relative_orbit_all_dates":lambda r,f:r[0]==f[0] and orbit(r)==orbit(f),
        "same_satellite_absolute_orbit":lambda r,f:r[0]==f[0] and r[3]==f[3],
        "same_satellite_absolute_orbit_data_take":lambda r,f:r[0]==f[0] and r[3:5]==f[3:5],
        "same_satellite_absolute_orbit_data_take_time_intersection":lambda r,f:r[0]==f[0] and r[3:5]==f[3:5] and max(r[1],f[1])<=min(r[2],f[2])}
    return dict(distinct_focused_products=len(focus),counts_in_pairs={k:sum(fun(r,f) for r,f in pairs) for k,fun in tests.items()})

def run(cache,output):
    shapes=footprints(cache.parent/"independent_pass_inventory"/"catalog_cache")
    raw=[]
    for r in shapes:
        sat,_,_,_,_,t0,t1,a,d=r["slug"][:-5].upper().split("-")
        raw.append((sat,t0,t1,a,d))
    assert len(raw)==145
    meta=zen_record(cache,17491518)
    def link(key):
        return next(f["links"]["self"] for f in meta["files"] if f["key"]==key)
    key="Dataset_S1_SatShipAI_outputs.zip"
    with zipfile.ZipFile(BytesIO(cached(link(key),cache/key))) as z:
        names=[m.groups() for f in z.namelist() if not f.startswith("__MACOSX/") and f.lower().endswith(".csv") and (m:=NAME.search(f))]
    assert len(names)==len(set(names))
    key="s1_metadata.ods"
    with zipfile.ZipFile(BytesIO(cached("https://zenodo.org/api/records/14197227/files/s1_metadata.ods/content",cache/key))) as z:
        dlr=[]
        for _,row in ET.iterparse(z.open("content.xml"),events=("end",)):
            if row.tag.endswith("}table-row"):
                first=row.find("{*}table-cell")
                if first is not None and (m:=NAME.fullmatch("".join(first.itertext()).strip())):dlr.append(m.groups())
                row.clear()
    url=link("Dataset_AIS_POS.parquet")
    tail=fetch(url,last=8)
    assert tail[4:]==b"PAR1"
    length=struct.unpack("<I",tail[:4])[0]
    p=pq.ParquetFile(BytesIO(b"PAR1"+fetch(url,last=length+8)))
    metadata=p.metadata
    date_idx=p.schema.names.index("Date")
    stats=[metadata.row_group(i).column(date_idx).statistics for i in range(metadata.num_row_groups)]
    times=[str(min(s.min for s in stats)),str(max(s.max for s in stats))] if all(s and s.has_min_max for s in stats) else None
    aoi=unary_union([shape(f["geometry"]) for f in json.loads(cached(link("AOI.geojson"),cache/"AOI.geojson"))["features"]])
    inside=lambda r:r["geometry"].intersection(aoi).area>0
    dated=lambda r:"20230701"<=r["start"][:8]<"20231001"
    positive_control=json.loads((cache/"UE_agency_grds.json").read_bytes())["value"]
    control=[m.groups() for r in positive_control if (m:=NAME.fullmatch(r["Name"].removesuffix(".SAFE"))) and
             m.group(2) in ("20240403T052438","20240403T052503")]
    assert compare(raw,control)["counts_in_pairs"]["same_satellite_absolute_orbit_data_take_time_intersection"]==2
    result=dict(RFInject_arrays=len(raw),MMDEC={**compare(raw,names),"AIS_parquet_rows":metadata.num_rows,
                    "AIS_parquet_rowgroups":metadata.num_row_groups,"AIS_parquet_footer_bytes":length+8,
                    "AIS_date_range_from_statistics":times,"RFInject_in_MMDEC_date_window":sum(dated(r) for r in shapes),
                    "RFInject_with_positive_area_in_AOI_any_date":sum(inside(r) for r in shapes),
                    "RFInject_positive_area_and_date":sum(inside(r) and dated(r) for r in shapes)},
                DLR={**compare(raw,dlr),"source_feature_rows_with_product_names":len(dlr)},
                same_collection_positive_control=dict(dataset="UEIKAP",matched_GRD_slices=2))
    write_atomic(output/"source_catalogs.json",(json.dumps(result,indent=2)+"\n").encode())

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();run(a.cache.resolve(),a.output.resolve())
