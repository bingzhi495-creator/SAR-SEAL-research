"""Historical Finland facility inventory and matched focused/echo footprint checks, no ship reports."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import requests
from pyproj import CRS, Transformer
from shapely.geometry import Point,mapping,shape
from shapely.ops import unary_union
from screen import HERE, masks,list_raw,read,write
from finland import PRODUCT

ID="8b73c806-380d-4f02-8aa7-4a86b8131a8e"
PORTAL="https://metadata.helcom.fi/geonetwork/srv/api/records/"+ID+"/formatters/xml"
ZIP="https://maps.helcom.fi/arcgis/rest/services/MADS/tools/GPServer/getAndCompressDataSource/execute"


def archive(cache):
    meta=cache/"helcom.xml";file=cache/"holas.zip"
    if not meta.exists():
        q=requests.get(PORTAL,timeout=40,auth=lambda req:req);q.raise_for_status();meta.write_bytes(q.content)
    description=" ".join(v.text or "" for v in ET.parse(meta).iter())
    assert "Data can be used freely" in description and "CC-BY" in description
    if not file.exists():
        r=requests.get(ZIP,params={"id":ID,"f":"json"},timeout=120,auth=lambda req:req);r.raise_for_status()
        url,=[v["value"]["url"] for v in r.json()["results"] if v["paramName"]=="output_zip"]
        q=requests.get(url,timeout=60,auth=lambda req:req);q.raise_for_status();file.write_bytes(q.content)
    return file


def read_turbines(path):
    with ZipFile(path) as z:
        assert z.testzip() is None
        dbf=z.read("wind_offshore_HOLAS3.dbf")
        shp=z.read("wind_offshore_HOLAS3.shp")
        crs=CRS.from_wkt(z.read("wind_offshore_HOLAS3.prj").decode())
    count,header_len,row_len=struct.unpack_from("<IHH",dbf,4)
    fields=[]
    i=32
    while dbf[i]!=13:
        name=dbf[i:i+11].split(b"\0")[0].decode("ascii")
        fields.append((name,dbf[i+16]))
        i+=32
    assert struct.unpack_from("<I",shp,32)[0]==1
    geo=Transformer.from_crs(crs,4326,always_xy=True)
    result=[];offset=100
    for i in range(count):
        rownum,halfwords=struct.unpack_from(">2i",shp,offset)
        assert rownum==i+1 and halfwords==10 and struct.unpack_from("<i",shp,offset+8)[0]==1
        lon,lat=geo.transform(*struct.unpack_from("<dd",shp,offset+12))
        offset+=8+halfwords*2
        start=header_len+row_len*i
        assert dbf[start]==32
        s=start+1
        rec={}
        for k,n in fields:
            rec[k]=dbf[s:s+n].decode("latin1").strip()
            s+=n
        if rec["country"]=="FI":
            result.append((rec,Point(lon,lat)))
    assert offset==len(shp)
    return count,result


def prepare_focused(data,water):
    sys.path.insert(0,str(HERE.parent/"north_atlantic_source_check"))
    from instrument import header,roots,catalogue_matches
    location=data/"finnish_independent_sea/metadata"
    product_meta=roots(PRODUCT,location)
    with ThreadPoolExecutor(6) as pool:
        headers=list(pool.map(lambda i:header(PRODUCT,i,location),range(product_meta["bursts"])))
    resolved,overlapping=catalogue_matches(PRODUCT,headers,location,water)
    features=[]
    for h,match,multiplicity in resolved:
        features.append(dict(type="Feature",geometry=mapping(match[6]),
            properties=dict(index=h["i"],swath=h["swath"],first_measured_utc=h["first"].isoformat(),
                last_estimated_utc=h["last_estimate"].isoformat(),pulses=h["shape"][0],footprint_iou=match[7])))
    write(data/HERE.name/"matched.geojson",dict(type="FeatureCollection",features=features))
    return features,product_meta


def run(project,data):
    cache=data/HERE.name
    whole,finland=read_turbines(archive(cache))
    raw=list_raw(project,data)[PRODUCT]
    water=masks(cache,data)["FIN"]
    features,metadata=prepare_focused(data,water)
    # Individual units explicitly reported as operating and constructed before 2021.
    # Exact date of construction is not available for a same-year commissioning.
    admitted=[(r,p) for r,p in finland if r["Status"].lower()=="operational" and
              r["Status_ori"]=="Operational (turbine)" and int(r["CN_turbine"])==1 and 0<int(r["End_year"])<2021]
    assert len({pt.wkb for _,pt in admitted})==len(admitted)
    poly=unary_union([shape(f["geometry"]) for f in features])
    selected=shape(read(data/"finnish_independent_sea/selected_geometry.json"))
    groups={"all_historical_finnish_records":admitted,"inside_raw_parent":[x for x in admitted if raw.covers(x[1])],
         "inside_parent_finnish_water":[x for x in admitted if raw.intersection(water).covers(x[1])],
         "inside_unique_focused_burst_union_finnish_water":[x for x in admitted if poly.intersection(water).covers(x[1])],
         "inside_registered_auxiliary_finnish_burst_water":[x for x in admitted if selected.intersection(water).covers(x[1])]}
    return dict(source="HELCOM HOLAS 3 Dataset (2023), Wind farms, 2016–2021 status reporting, CC-BY with attribution",
        archive_crc_verified=True,dataset_point_rows=whole,finnish_rows=len(finland),finnish_status_counts=dict(Counter(r["Status"] for r,p in finland)),
        confirmed_point_rule="Country FI; status Operational (turbine), capacity count 1, construction end year before 2021; deduplicate equal positions.",
        samples={k:dict(units=len(v),artificial_islands=sum(r["Foundation"]=="Artificial island" for r,p in v),
                     completion_year=dict(Counter(r["End_year"] for r,p in v))) for k,v in groups.items()},
        paired_catalogue=dict(total_raw_groups=metadata["bursts"],uniquely_joined_VV_focused_bursts=len(features),
            minimum_two_catalogue_iou=min(f["properties"]["footprint_iou"] for f in features)),
        signal_role="A reported fixed facility constrains object identity at its charted location, but individual RD responses, mixed objects within the cell, spatial support and target-free surrounding waters have not been established here.",
        native_rd_facility_training_windows=0)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("project",type=Path);q.add_argument("data",type=Path)
    a=q.parse_args();write(HERE/"fixed_reference.json",run(a.project,a.data))

