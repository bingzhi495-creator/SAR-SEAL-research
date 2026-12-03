"""Re-admit four fixed Charleston Capella scenes with USGS and optional NOAA geometry."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from pyproj import Transformer
import requests
import shapely
from shapely.geometry import box,shape
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
ARCHIVE=PUBLIC/"capella_august_cross_port_intake"
USGS=PUBLIC/"charleston_usgs_water_access"
sys.path.insert(0,str(ARCHIVE))

def source_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

preflight=source_module("charleston_august_registered_intake",ARCHIVE/"preflight.py")
official=source_module("scoped_usgs_charleston_water_authority",USGS/"water_access.py")
capella=preflight.capella
CAP_AIS=int(3.1*1024**2)
DAYS={
 "2024-08-11":(179560991,1452899,1852689,"c103f028"),
 "2024-08-26":(202452879,1453729,1871965,"62fe9f8e"),
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def portal(**params):
    with requests.Session() as session:
        session.trust_env=False
        with session.get(official.LAYER,params=params,headers={"Accept-Encoding":"identity"},
                         stream=True,timeout=(6,21),allow_redirects=False) as response:
            response.raise_for_status()
            content=response.raw.read(official.MAX_BYTES+1)
    if len(content)>official.MAX_BYTES:
        raise ValueError("USGS water metadata page exceeds the declared limit")
    data=json.loads(content)
    if "error" in data or data.get("exceededTransferLimit"):
        raise ValueError("USGS water metadata is incomplete")
    return data,len(content)

def usgs_water():
    expected=json.loads((USGS/"result.json").read_bytes())
    bounds=box(*official.BBOX)
    query=dict(where=official.CATEGORY,geometry=",".join(map(str,official.BBOX)),
               geometryType="esriGeometryEnvelope",inSR=4326,spatialRel="esriSpatialRelIntersects")
    listing,listing_bytes=portal(f="json",returnIdsOnly="true",**query)
    ids=sorted(listing["objectIds"])
    fingerprint=hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()
    if len(ids)!=48 or fingerprint!=expected["ids_sha256"]:
        raise ValueError("USGS feature inventory differs from previously verified input")

    def page(ids_page):
        data,n=portal(f="geojson",where=official.CATEGORY,objectIds=",".join(map(str,ids_page)),
              outFields="objectid,ftype",outSR=4326,returnGeometry="true",geometryPrecision=6,
              maxAllowableOffset=official.SIMPLIFY_DEGREES)
        index={int(row["id"]):row for row in data["features"]}
        if sorted(index)!=ids_page:
            raise ValueError("USGS geometry response does not cover the requested feature IDs exactly")
        return [index[i] for i in ids_page],n

    batches=[ids[i:i+official.BATCH] for i in range(0,len(ids),official.BATCH)]
    with ThreadPoolExecutor(3) as pool: parts=list(pool.map(page,batches))
    arrays={"445":[],"460":[]}
    for rows,_ in parts:
        for v in rows:
            key=str(int(v["properties"]["ftype"]))
            geom=shapely.make_valid(shape(v["geometry"])).intersection(bounds)
            if key not in arrays or geom.is_empty:
                raise ValueError("USGS water feature outside declared type or footprint")
            arrays[key].append(geom)
    feature_counts={k:len(v) for k,v in arrays.items()}
    assert feature_counts==expected["feature_counts"]
    projection=Transformer.from_crs(4326,32617,always_xy=True)
    wet=transform(projection.transform,shapely.union_all([x for geoms in arrays.values() for x in geoms]))
    planned=wet.buffer(-20)
    assert abs(planned.area/1e6-expected["interior_20m_area_km2"])<0.01
    receipt=dict(source=official.LAYER,source_receipt_sha256=digest(USGS/"result.json"),ids_sha256=fingerprint,
                 geographic_bbox=official.BBOX,water_feature_counts=feature_counts,
                 measured_body_bytes=listing_bytes+sum(n for _,n in parts),
                 declared_coordinate_simplification_degrees=official.SIMPLIFY_DEGREES,
                 water_union_km2=wet.area/1e6,inset_20m_km2=planned.area/1e6)
    print("USGS water reproduced",receipt["inset_20m_km2"],flush=True)
    return planned,receipt

def independent_chart():
    stop=time.monotonic()+140
    while time.monotonic()<stop:
        try:
            import fiona
            break
        except ModuleNotFoundError:
            time.sleep(3)
    else:
        return None,dict(status="NOAA runtime unavailable in bounded preflight window")
    # One small chart whose exact object and water decoding were verified independently.
    method=source_module("bounded_us5chsfd_chart",ARCHIVE/"chart_recovery.py")
    geom,check=method.fetch("US5CHSFD",206712)
    if geom is None:
        return None,check
    projection=Transformer.from_crs(4326,32617,always_xy=True)
    accepted=transform(projection.transform,geom).buffer(-20)
    baseline=json.loads((ARCHIVE/"s57_dictionary_check.json").read_bytes())
    assert check["sha256"]==baseline["sha256"]
    assert abs(accepted.area/1e6-baseline["water_area_km2"])<1e-8
    check.update(scope="current NOAA chart decoded by exact ranges; supporting check only",
                 inset_20m_km2=accepted.area/1e6,installed_reader=fiona.__version__)
    print("NOAA water independently reproduced",check["inset_20m_km2"],flush=True)
    return accepted,check

def intake_case(port,stem,shore,day):
    try:
        info,inputs=capella.assess(port,stem,shore,staged_input=True)
        state,footprint,region,project=info
        source=state.pop("census_counties")
        offsets=np.ascontiguousarray(inputs["offsets"],dtype="<i8")
        state.update(water_source=source,planned_range_count=len(offsets),
            planned_range_bytes_each=state["planned_signal_bytes"]//len(offsets),
            planned_exact_offsets_sha256=hashlib.sha256(offsets.tobytes()).hexdigest(),
            official_cphd_total_bytes=inputs["object_bytes"])
        frame,rc=day.result()
        state["AIS"]=rc
        if frame is not None:
            state["USGS_counts"]=preflight.counts(frame,footprint,region,project,state["pvp_utc"])
        print("PRIMARY",stem,state.get("USGS_counts"),flush=True)
        return state,footprint,region,project,frame
    except Exception as error:
        return dict(port=port,stem=stem,stac=capella.url(stem),terminal=type(error).__name__,
                    diagnostic=str(error)[:200],waveform_bytes=0),None,None,None,None

def write(name, data):
    with (HERE/name).open("x",encoding="utf8") as stream:
        json.dump(data,stream,allow_nan=False,indent=2,sort_keys=True)
        stream.write("\n")

def run():
    capella.CENSUS["Charleston"]=32617
    previous=json.loads((ARCHIVE/"intake.json").read_bytes())
    original=next(v for v in previous["ais_member_receipts"] if v["day"]=="2024-08-11")
    assert original["crc"]==DAYS["2024-08-11"][-1]
    assert sum(v[1]+73 for v in DAYS.values())<=CAP_AIS
    cases=tuple(row for row in preflight.CASELIST if row[0]=="Charleston")
    assert len(cases)==4
    with ThreadPoolExecutor(max_workers=8) as pool:
        shore=pool.submit(usgs_water)
        chart=pool.submit(independent_chart)
        days={key:pool.submit(preflight.day_data,key,spec) for key,spec in DAYS.items()}
        work=[]
        for port,stem in cases:
            date=stem.split("_")[-2][:8]
            key=f"{date[:4]}-{date[4:6]}-{date[6:8]}"
            work.append(pool.submit(intake_case,port,stem,shore,days[key]))
        captures=[item.result() for item in as_completed(work)]
        abi=[f.result()[1] for f in days.values()]
        chart_water,chart_receipt=chart.result()
    ais_bytes=sum(r["ais_body_bytes"] for r in abi)
    assert ais_bytes<=CAP_AIS
    result=dict(phase_signal_bytes_read=0,ais_total_body_bytes=ais_bytes,ais_cap_bytes=CAP_AIS,
        AIS_crc_member_receipts=abi,NOAA_independent_route=chart_receipt,case_results=[])
    for state,footprint,region,project,frame in captures:
        if chart_water is not None and region is not None and frame is not None:
            common=region.intersection(chart_water)
            state["NOAA_and_USGS_common_geometry_area_km2"]=common.area/1e6
            state["NOAA_and_USGS_counts"]=preflight.counts(frame,footprint,common,project,state["pvp_utc"])
        if "USGS_counts" in state:
            state["proposal_only"]=(state["USGS_counts"]["distinct_tight_common_water"]>=4
                                    and state["modeled_max_hann_fwhm_m"]<=24)
        result["case_results"].append(state)
        print("CASE",json.dumps(state,allow_nan=False),flush=True)
    result["case_results"].sort(key=lambda state:state["stem"])
    write("admission.json",result)

if __name__=="__main__":
    run()
