"""Aggregate hand-read historical wind reference overlaps, without using automatic class predictions."""
from collections import Counter
from datetime import datetime,timezone,timedelta
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import json
import re
import sys
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from audit import Record,domain,read,overlap


def polygons(path,field):
    from shapely.geometry import shape
    g=read(path)
    assert g["crs"]["properties"]["name"].endswith("CRS84")
    out=[]
    for f in g["features"]:
        geom=shape(f["geometry"])
        assert geom.geom_type=="MultiPolygon" and len(geom.geoms)==1
        center=geom.centroid
        label=int(f["properties"][field])
        assert label in {0,1,2,3}
        out.append(Record((),(center.x,center.y),"",str(label)))
    return out


def stable(a,b):
    from pyproj import Geod
    # Use a spherical tree only as a generous prefilter; WGS84 ellipsoidal distance decides the 100 m gate.
    def cart(rows):
        lon,lat=np.deg2rad([r.point for r in rows]).T
        return np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=-1)
    geod=Geod(ellps="WGS84")
    pairs=cKDTree(cart(a)).query_ball_tree(cKDTree(cart(b)),120/6371008.8)
    edges=[(i,j) for i,indices in enumerate(pairs) for j in indices
           if geod.inv(*a[i].point,*b[j].point)[2]<=100]
    ac,bc=Counter(i for i,_ in edges),Counter(j for _,j in edges)
    return [(a[i],b[j]) for i,j in edges if ac[i]==1 and bc[j]==1]


def author_events(c):
    import shapely
    data=pq.ParquetFile(c/"swath_profile_time_series_validation.parquet")
    assert set(data.schema_arrow.names)=={"unit_id","acquisition_date","label","orbit_direction"}
    # Predicted quarterly labels are deliberately not read. This file supplies the author's site geometry only.
    locations=pq.ParquetFile(c/"DeepOWT_locations_quarterly_labels.parquet")
    crs=json.loads(locations.schema_arrow.metadata[b"geo"])["columns"]["geometry"]["crs"]
    assert crs["id"]=={"authority":"EPSG","code":4326}
    xy=locations.read(columns=["unit_id","geometry"]).to_pandas()
    assert xy.unit_id.is_unique
    ev=data.read().to_pandas()
    assert ev.unit_id.isin(xy.unit_id).all()
    return ev,dict(zip(xy.unit_id,shapely.from_wkb(xy.geometry.to_numpy())))


def exact_date(day,product,ev,xy,dom,project):
    src=project/"engineering_local/safe_annotations"/product/"IW1.xml"
    direction=ET.parse(src).getroot().findtext(".//pass").upper()
    iso=day[:4]+"-"+day[4:6]+"-"+day[6:]
    selected=ev[ev.acquisition_date.str.startswith(iso)]
    bounds=re.findall(r"\d{8}T\d{6}",product)
    start,end=[datetime.strptime(t,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for t in bounds]
    counts={}
    for row in selected.itertuples(index=False):
        instant=datetime.strptime(row.acquisition_date,"%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        same_dir=row.orbit_direction==direction
        ok=start<=instant<=end
        nearby=start-timedelta(seconds=60)<=instant<=end+timedelta(seconds=60)
        point=xy[row.unit_id]
        rec=Record((),(point.x,point.y),"",str(row.label))
        for bucket,include in [("same_utc_day",True),("same_day_direction",same_dir),
                ("same_direction_product_time",same_dir and ok),("same_direction_product_time_plusminus60s",same_dir and nearby)]:
            if include:
                counts.setdefault(bucket,[]).append(rec)
    result={}
    for k in ["same_utc_day","same_day_direction","same_direction_product_time","same_direction_product_time_plusminus60s"]:
        recs=counts.get(k,[])
        result[k]=dict(author_events=len(recs),**overlap(recs,dom))
    result["manual_rows_with_duplicate_site_time_direction_on_this_date"]=int(selected.duplicated(
        ["unit_id","acquisition_date","orbit_direction"],keep=False).sum())
    return result


def main(project,data,cache,out):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    import shapely
    from shapely.geometry import shape
    from shapely.ops import transform
    a=polygons(cache/"gt_2019Q4_nsb.geojson","Y2019Q4")
    b=polygons(cache/"gt_2021Q2_nsb.geojson","Y2021Q2")
    q=polygons(cache/"gt_2016Q3-2021Q1_nsb.geojson","Y2020Q3")
    from openpyxl import load_workbook
    book=load_workbook(cache/"official_table1.xlsx",read_only=True,data_only=True)
    tab={r[2]:{"wind_turbine":r[3],"construction":r[4],"substation":r[5]}
         for r in book.active.values if r[2] in {"2019Q4_nsb","2021Q2_nsb"}}
    book.close()
    codes={k:dict(Counter(t.category for t in s)) for k,s in [("2019Q4_nsb",a),("2021Q2_nsb",b),("2020Q3_subsample",q)]}
    # The author's published counts for the 2021 snapshot put turbines at 4016, not 253.
    # Quarantine cross-date semantic status; preserve the full geometry-only audit.
    assert codes["2019Q4_nsb"]["2"]==tab["2019Q4_nsb"]["wind_turbine"]
    assert codes["2021Q2_nsb"]["1"]==tab["2021Q2_nsb"]["wind_turbine"]!=codes["2021Q2_nsb"]["2"]
    paired=stable(a,b)
    sets={"2019Q4_all_boundary_objects":a,"2021Q2_all_boundary_objects":b,
          "2019Q4_2021Q2_unique_geometry_only":[r for _,r in paired],
          "2020Q3_manual_subsample_all_sites":q,
          "2020Q3_manual_subsample_codes_2_or_3":[r for r in q if r.category in {"2","3"}]}
    ev,xy=author_events(cache)
    feat,=read(cache/"gt_nsb_gridded.geojson")["features"]
    scope=shapely.segmentize(shape(feat["geometry"]),.01)
    days={}
    for day in ["20200824","20200910"]:
        dom=domain(project,data/"dense_later_replay"/day,day)
        sea,forward,west,north,cells,_=dom
        covered=transform(forward.transform,scope)
        if covered.covers(sea.buffer(30)):
            total=int(cells.sum())
        else:
            total=0
            for first in range(0,len(cells),128):
                r,c=np.nonzero(cells[first:first+128])
                total+=int(shapely.contains_xy(covered,west+20*(c+.5),north-20*(r+first+.5)).sum())
        p=read(project/"later_acquisitions"/day/"private/water_ne.geojson")["features"][0]["properties"]["product"]
        days[day]=dict(v1={k:overlap(s,dom) for k,s in sets.items()},
                       v1_hand_annotation_region_valid_cells=total,
                       v1_hand_annotation_region_valid_area_km2=total*.0004,
                       v3=exact_date(day,p,ev,xy,dom,project))
    out.write_text(json.dumps(dict(v1_release_totals={k:len(v) for k,v in sets.items()},
                                   v1_snapshot_raw_code_counts=codes,v1_published_class_counts=tab,
                                   same_semantic_status_bracketing_score=None,
                                   manual_reference_count_v3=len(ev),dates=days),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["project","data","cache","out"]:
        parser.add_argument("--"+name,required=True,type=Path)
    main(**vars(parser.parse_args()))
