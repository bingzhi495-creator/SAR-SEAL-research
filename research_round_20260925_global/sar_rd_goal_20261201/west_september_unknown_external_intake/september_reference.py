"""Audit September residual density and bounded open references to the 2020-09-10 scene."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from csv import reader
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from urllib.parse import quote

import requests
from shapely.geometry import Polygon, shape


AUGUST = "20200824"
SEPT = "20200910"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TIDE = "https://uhslc.soest.hawaii.edu/erddap/tabledap/global_hourly_gesla.csv"
PORT = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Ports_Data/FeatureServer/0/query"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"


def load(base, relative):
    body=(base/relative).read_bytes()
    return json.loads(body),{"ordinary_path":relative,"sha256":sha256(body).hexdigest()}


def fetch(url, cap, *, params=None, allowed=(200,)):
    for proxy in (True,False,True):
        with requests.Session() as session:
            session.trust_env=proxy
            session.auth=lambda request:request
            try:
                with session.get(url,params=params,headers={"Accept-Encoding":"identity"},timeout=(8,20),
                                 stream=True,allow_redirects=False) as response:
                    if response.status_code not in allowed:
                        raise ValueError(f"HTTP {response.status_code} at {url.split('?')[0]}")
                    body=response.raw.read(cap+1,decode_content=True)
                    if len(body)>cap:
                        raise ValueError("Public catalogue exceeded the agreed byte cap.")
                    return body,{"public_endpoint":url.split("?")[0],"request_params":params,
                                 "status":response.status_code,"bytes":len(body),"sha256":sha256(body).hexdigest()}
            except requests.RequestException as error:
                fail=type(error).__name__
    raise ConnectionError(f"{fail} while requesting public catalogue data.") from None


def utc(string):
    return datetime.fromisoformat(string.replace("Z","+00:00"))


def scene(source):
    official=next(item for item in source["catalogue"]["slc_products"] if item["date"]=="2020-09-10")
    data,receipt=fetch(CMR,16000,params={"concept_id":official["concept_id"],"page_size":3})
    entry,=json.loads(data)["feed"]["entry"]
    assert entry["id"]==official["concept_id"]
    points=[float(x) for x in entry["polygons"][0][0].split()]
    poly=Polygon(list(zip(points[1::2],points[::2])))
    if any(abs(a-b)>1e-9 for a,b in zip(poly.bounds,official["bbox_wsen"])):
        raise ValueError("Current official CMR footprint differs from the ordinary published receipt.")
    return poly, list(map(utc,(entry["time_start"],entry["time_end"]))),receipt


def overlap_summary(released, previously_typed, support):
    current=released["points"]["released_true"]
    if (current["tp"],current["fp"],released["reference_ships"])!=(133,207,165):
        raise ValueError("Ordinary strong-point baseline changed.")
    if previously_typed["strong_point"]["by_day"]!=current["days"]:
        raise ValueError("Ordinary 133/207 count and typed geographic strata disagree.")
    dates={}
    for day in (AUGUST,SEPT):
        footprint=support["full_measured_cells"][day]*.0004
        row=current["days"][day]
        exact=released["by_day"][day]
        shared=exact["old_shared"]["unmatched"]
        extension=exact["added_original"]["unmatched"]-exact["released_true"]["unmatched"]
        if shared+extension!=row["unmatched"]:
            raise ValueError("Near-site audit requires the strong-point coverage split.")
        dates[day]={"actual_measured_ground_water_km2":footprint,
                    "historical_roles":row,"unmatched_per_1000_km2":row["unmatched"]*1000/footprint,
                    "confirmed_nonship_per_1000_km2":row["explicit_nonship"]*1000/footprint,
                    "unmatched_geographic_facility_counts":previously_typed[
                        "remaining_typed_role_counts_by_day"][day]["unmatched"],
                    "unmatched_original_shared_support":shared,
                    "unmatched_support_extension":extension}
    a,b=dates[AUGUST],dates[SEPT]
    area=a["actual_measured_ground_water_km2"]+b["actual_measured_ground_water_km2"]
    if abs(area-released["area_km2"])>1e-6:
        raise ValueError("Published date-area counts and strong-point area disagree.")
    return {"frozen_historical_area_km2":area,"two_date_shared_water_km2":support["shared_measured_area_km2"],
            "per_date":dates,"september_fraction_of_exposure":b["actual_measured_ground_water_km2"]/area,
            "september_fraction_of_unmatched":b["historical_roles"]["unmatched"]/current["breakdown"]["unmatched"],
            "september_over_august_unmatched_density_ratio":b["unmatched_per_1000_km2"]/a["unmatched_per_1000_km2"],
            "newly_scored_candidate_rows":0}


def gap(acquisition,reference):
    start,stop=reference
    return max((start-acquisition).total_seconds(),(acquisition-stop).total_seconds(),0)


def optical(polygon,times):
    windows={"near_5_min":(times[0]-timedelta(minutes=5),times[1]+timedelta(minutes=5)),
       "same_utc_day":(utc("2020-09-10T00:00:00Z"),utc("2020-09-10T23:59:59Z")),
       "adjacent_day_control":(utc("2020-09-09T00:00:00Z"),utc("2020-09-11T23:59:59Z"))}

    def query(collection, label):
        period="/".join(t.isoformat().replace("+00:00","Z") for t in windows[label])
        args={"collections":collection,"datetime":period,"bbox":",".join(map(str,polygon.bounds)),"limit":70}
        data,receipt=fetch(STAC,650000,params=args)
        page=json.loads(data)
        if any(item["rel"]=="next" for item in page["links"]):
            raise ValueError("Catalogue query truncated")
        matching=[item for item in page["features"] if item["geometry"] and shape(item["geometry"]).intersects(polygon)]
        times_and_items=[(gap(utc(it["properties"]["datetime"]),times),it["id"]) for it in matching]
        best=min(times_and_items,default=None)
        return receipt | {"bbox_items":len(page["features"]),"exact_nominal_mother_intersection_items":len(matching),
                          "closest_item_to_radar_window_utc_seconds":best[0] if best else None,
                          "closest_catalogue_item":best[1] if best else None}
    scopes=[(c,k) for c in ("sentinel-2-l2a","landsat-c2-l2") for k in windows]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return {c+"/"+label:value for (c,label),value in zip(scopes,pool.map(lambda k:query(*k),scopes),strict=True)}


def tides():
    checks={
      "mother_region_2020":("latitude>=4.91&latitude<=7.18&longitude>=2.78&longitude<=5.39","2020"),
      "wider_gulf_region_2020":("latitude>=3.9&latitude<=7.5&longitude>=-3&longitude<=9","2020"),
      "same_region_lagos_1995_positive":("latitude>=6.40&latitude<=6.44&longitude>=3.40&longitude<=3.43","1995"),
    }
    output={}
    for label,(area,year) in checks.items():
        constraints=area+f"&time>={year}-09-10T02:30:00Z&time<={year}-09-10T08:30:00Z"
        query="station_name,station_code,agency_id,time,flag1,flag2&"+constraints
        data,receipt=fetch(TIDE+"?"+quote(query,safe="&,"),30000,allowed=(200,404))
        if receipt["status"]==404 and b"nRows = 0" not in data:
            raise ValueError("A no-row status must explicitly identify an empty ERDDAP result.")
        rows=list(reader(StringIO(data.decode())))[2:] if receipt["status"]==200 else []
        output[label]=receipt | {"query_conditions":constraints,"returned_rows":len(rows),
                                  "stations":sorted({item[0] for item in rows})}
    return output


def portwatch():
    fields="date,portid,portname,portcalls,portcalls_container,portcalls_dry_bulk,portcalls_general_cargo,portcalls_roro,portcalls_tanker"
    output={}
    for label,condition in {"september":"month=9 AND day BETWEEN 9 AND 11","august":"month=8 AND day BETWEEN 23 AND 25"}.items():
        query={"f":"json","where":"portid='port626' AND year=2020 AND "+condition,"outFields":fields,
               "returnGeometry":"false","orderByFields":"date ASC","resultRecordCount":10}
        body,receipt=fetch(PORT,12000,params=query)
        result=json.loads(body)
        rows=[item["attributes"] for item in result["features"]]
        if len(rows)!=3 or result.get("exceededTransferLimit") or any(p["portname"]!="Lagos" for p in rows):
            raise ValueError("Unexpected Lagos commercial day aggregates")
        output[label]=receipt | {"port_call_rows":rows}
    return output


def main(directory,output):
    released,r=load(directory,"west_coherence_support_release/results.json")
    typed,t=load(directory,"west_mixed133_overlap_counterfactual/receipt.json")
    support,s=load(directory,"west_common_water_nonship_recurrence/results.json")
    chart,c=load(directory,"west_2020_chart_independent_reference/source_receipt.json")
    poly,times,scene_receipt=scene(chart)
    with ThreadPoolExecutor(max_workers=3) as pool:
        o=pool.submit(optical,poly,times)
        tide=pool.submit(tides)
        calls=pool.submit(portwatch)
    result={"date_specific_geographic_audit":overlap_summary(released,typed,support),
           "scene_catalogue_receipt":scene_receipt,"optical_public_catalogue_checks":o.result(),
           "tide_public_archive_checks":tide.result(),"IMF_daily_port_call_controls":calls.result(),
           "input_ordinary_receipts":[r,t,s,c],"radar_waveform_bytes_read":0,
           "new_confirmed_candidate_identities":0,"new_formal_area_km2":0}
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_public_continuation",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    main(args.ordinary_public_continuation,args.output)
