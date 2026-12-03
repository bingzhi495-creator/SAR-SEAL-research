"""Check three documented coastal raw examples against anonymous independent archives."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
from hashlib import sha256
from pathlib import Path
import json

import requests
from shapely.geometry import Point, Polygon

HERE=Path(__file__).resolve().parent
CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
HF="https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
TAB="https://tabular-api.data.gouv.fr/api/resources/"
CROSS="fae6bc13-fe4c-4838-b281-b16628b7babe"
STAT="5d3c65fb-c861-4b22-b8aa-1eab58e3d9db"
SOURCES={
    "channel":("S1B_IW_RAW__0SDV_20201227T060640_20201227T060713_024884_02F5F6_CAB1",
               "s1b-iw-raw-s-vh-20201227t060640-20201227t060713-024884-02f5f6.zarr",
               "0a9f108c-0ae9-47cf-ac6e-2747bae59b85"),
    "ecuador":("S1A_IW_RAW__0SDV_20220720T233651_20220720T233724_044190_054649_ADC5",
               "s1a-iw-raw-s-vv-20220720t233651-20220720t233724-044190-054649.zarr",
               "6aba06f8-ec91-47df-b4ef-5b4e98a69708"),
    "belize_gulf":("S1A_IW_RAW__0SDV_20231120T114600_20231120T114633_051300_063088_8693",
                   "s1a-iw-raw-s-vv-20231120t114600-20231120t114633-051300-063088.zarr",
                   "b807a6ae-7122-4f45-84b8-232ff8d7fe4f"),
}
CATEGORIES=("nombre_flotteurs_commerce_impliques","nombre_flotteurs_peche_impliques",
            "nombre_flotteurs_plaisance_impliques","sans_flotteur_implique")


def request(url, params=None, cap=65000, proxy=False):
    with requests.Session() as client:
        client.trust_env=proxy
        with client.get(url,params=params,timeout=(7,14),stream=True,auth=lambda request:request) as response:
            response.raise_for_status()
            raw=response.raw.read(cap+1,decode_content=True)
            assert len(raw)<=cap
    return json.loads(raw),dict(bytes=len(raw),sha256=sha256(raw).hexdigest(),status=response.status_code)


def nasa(name):
    for _ in range(2):
        try:
            doc,proof=request(CMR,dict(provider="ASF",producer_granule_id=name))
            break
        except requests.RequestException as failure:
            last=failure
    else:
        raise last
    rec,= [x for x in doc["feed"]["entry"] if x["title"]==name+"-RAW"]
    nums=list(map(float, rec["polygons"][0][0].split()))
    geo=Polygon(list(zip(nums[1::2],nums[::2])))
    assert geo.is_valid
    return geo,(rec["time_start"],rec["time_end"]),dict(concept_id=rec["id"],receipt=proof,
             parent_bounds_wsen=geo.bounds,raster_time_utc=(rec["time_start"],rec["time_end"]))


def metadata(source):
    endpoint=f"{HF}{source}/burst_0/echo/zarr.json"
    doc,proof=request(endpoint,cap=4096,proxy=True)
    assert doc["zarr_format"]==3 and doc["data_type"]=="complex64"
    return dict(uri=endpoint,header_response=proof,shape=doc["shape"],dtype=doc["data_type"],
                waveform_bytes_read=0)


def dt(text):
    return datetime.fromisoformat(text.replace("Z","+00:00"))


def window(pair):
    t0,t1=map(dt,pair)
    d=timedelta(seconds=60)
    return (t0-d).isoformat(),(t1+d).isoformat()


def bounds(geo,lng="longitude",lat="latitude"):
    x0,y0,x1,y1=geo.bounds
    pad=.001
    return {lng+"__greater":x0-pad,lng+"__less":x1+pad,lat+"__greater":y0-pad,lat+"__less":y1+pad}


def table(resource,params):
    doc,digest=request(f"{TAB}{resource}/data/",params,38000)
    assert doc.get("meta",{}).get("total") is not None
    return doc["meta"]["total"],doc["data"],digest


def weather(resource,geom,pair):
    t0,t1=window(pair)
    parameters=dict(page_size=25,columns="validity_time,lon,lat",
                    validity_time__greater=t0,validity_time__less=t1)
    total,_,control=table(resource,parameters)
    count,rows,proof=table(resource,{**parameters,**bounds(geom,"lon","lat")})
    assert count<=len(rows)
    inside=sum(geom.covers(Point(row["lon"],row["lat"])) for row in rows)
    return dict(resource_id=resource, search_utc=(t0,t1), worldwide_window_rows=total,
                same_window_bbox_ship_weather_observations=count, polygon_qualified_ship_weather_rows=inside,
                global_receipt=control, local_receipt=proof)


def cross(geo,pair):
    t0,t1=window(pair)
    params=dict(page_size=25,columns="operation_id,date_heure_reception_alerte,"
                "date_heure_fin_operation,type_operation,latitude,longitude")
    initial,_,national=table(CROSS,dict(params,date_heure_reception_alerte__greater=t0,
                                      date_heure_reception_alerte__less=t1))
    during,rows,ongoing=table(CROSS,{**params,**bounds(geo), "date_heure_reception_alerte__less":t1,
                                    "date_heure_fin_operation__greater":t0})
    assert during<=len(rows)
    inside=[r for r in rows if geo.covers(Point(r["longitude"],r["latitude"]))]
    same_time=[r for r in inside if dt(t0)<=dt(r["date_heure_reception_alerte"])<=dt(t1)]
    fields=dict()
    extra=None
    if inside:
        ids=",".join(str(r["operation_id"]) for r in inside)
        count,stat,extra=table(STAT,dict(columns="operation_id,"+",".join(CATEGORIES),page_size=25,
                                        operation_id__in=ids))
        assert count<=len(stat)
        fields={category:sum(int(r[category] or 0) for r in stat) for category in CATEGORIES}
    return dict(search_utc=(t0,t1), national_new_alerts=initial, bbox_temporally_overlapping_operations=during,
                nominal_polygon_overlapping_operation_coordinates=len(inside),
                polygon_alerts_during_window=len(same_time), anonymous_incident_counts=fields,
                joined_receipt=extra,national_new_alerts_receipt=national,
                joint_time_rectangle_operation_receipt=ongoing, eligible_vessel_point_records=0)


def record(case, config):
    raw,source,annual=config
    polygon,times,rad=nasa(raw)
    with ThreadPoolExecutor(3) as p:
        science=p.submit(metadata,source)
        meteo=p.submit(weather,annual,polygon,times)
        history=p.submit(cross,polygon,times) if case=="channel" else None
        result=dict(radar=rad)
        for label,pending in (("public_echo_metadata",science),("weather",meteo),("civil_incidents",history)):
            if pending is None:
                continue
            try:
                result[label]=pending.result()
            except (ValueError,AssertionError,OSError,requests.RequestException) as fail:
                result[label]=dict(error=type(fail).__name__)
    return case,result


def run():
    with ThreadPoolExecutor(3) as pool:
        jobs={key:pool.submit(record,key,cfg) for key,cfg in SOURCES.items()}
        items={}
        for key,future in jobs.items():
            try:
                case,receipt=future.result()
                items[case]=receipt
            except (requests.RequestException,ValueError,AssertionError) as failure:
                items[key]=dict(error=type(failure).__name__)
    doc=dict(cases=items,individual_locations_saved=0,individual_ids_saved=0,score_executed=False)
    with (HERE/"coastal_receipt.json").open("x",encoding="utf-8") as f:
        json.dump(doc,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(doc,sort_keys=True),flush=True)


if __name__=="__main__":
    run()

