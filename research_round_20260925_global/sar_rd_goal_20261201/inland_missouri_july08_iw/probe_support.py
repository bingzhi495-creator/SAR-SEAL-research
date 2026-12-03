"""Verify a mapped Omaha section and publisher echo metadata without reading waveform."""
import json
import math
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor

import requests
import shapely
from shapely.geometry import box,shape
from shapely.ops import transform,unary_union
from probe import AOI, get, projected_area, NHD

HERE=Path(__file__).resolve().parent
LOCAL=box(-96.03,40.94,-95.82,41.35)
ECHO=("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
      "s1a-iw-raw-s-vv-20250708t001344-20250708t001424-059985-0773a9.zarr/burst_0/echo/zarr.json")


def layer(url,clause):
    args=dict(f="geojson",geometry=",".join(map(str,LOCAL.bounds)),geometryType="esriGeometryEnvelope",
              inSR=4326,outSR=4326,returnGeometry="true",geometryPrecision=6,maxAllowableOffset=.00002,
              outFields="FCode,GNIS_Name",where=clause)
    raw=get(url,520000,args)
    doc=json.loads(raw)
    assert doc.get("type")=="FeatureCollection" and not doc.get("exceededTransferLimit")
    return [(shapely.make_valid(shape(f["geometry"])),{k.casefold():v for k,v in f["properties"].items()}) 
            for f in doc["features"]],dict(url=url,http_status=200,sha256=sha256(raw).hexdigest(),body_bytes=len(raw))


def echo():
    with requests.Session() as client:
        with client.get(ECHO,timeout=(7,12),auth=lambda req:req,stream=True) as response:
            response.raise_for_status()
            raw=response.raw.read(4097,decode_content=True)
            assert len(raw)<=4096
    item=json.loads(raw)
    assert item["zarr_format"]==3 and item["data_type"]=="complex64"
    return dict(http_status=200,metadata_bytes=len(raw),sha256=sha256(raw).hexdigest(),
            source=ECHO,dtype=item["data_type"],shape=item["shape"],waveform_bytes=0)


def river():
    with ThreadPoolExecutor(2) as pool:
        area_job=pool.submit(layer,NHD,"FCode=46006")
        linear_job=pool.submit(layer,NHD.replace("/9/","/6/"),"GNIS_Name='Missouri River'")
        lines,linear_proof=linear_job.result()
        areas,area_proof=area_job.result()
    common=LOCAL.intersection(AOI)
    center=unary_union([g for g,_ in lines]).intersection(common)
    lat,lon=common.centroid.y, common.centroid.x
    factor=111319.491*math.cos(math.radians(lat))
    plane=lambda x,y:((x-lon)*factor,(y-lat)*111132.954)
    hits=[g for g,p in areas if p["fcode"]==46006 and g.intersection(center).length>0]
    patch=unary_union(hits).intersection(common)
    assert lines and hits and not patch.is_empty
    return dict(federal_centerline_length_within_approximate_local_region_km=transform(plane,center).length/1000,
                mapped_river_polygon_area_in_region_km2=projected_area(patch,lat,lon),
                local_diagnostic_bounds=LOCAL.bounds, matched_perennial_water_features=len(hits),
                water_class=46006, centerline_features=len(lines),
                centerline_receipt=linear_proof, water_receipt=area_proof)


def run():
    with ThreadPoolExecutor(2) as pool:
        a,b=pool.submit(river),pool.submit(echo)
        out=dict(mapped_local_river=river_result(a), public_raw_array_metadata=b.result())
    with (HERE/"missouri_support.json").open("x",encoding="utf-8") as f:
        json.dump(out,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(out,sort_keys=True),flush=True)


def river_result(future):
    try:
        return future.result()
    except (ValueError,AssertionError,requests.RequestException) as failure:
        return dict(error=type(failure).__name__)


if __name__=="__main__":
    run()

