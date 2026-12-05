"""Probe the anonymous subset of the S1C/D no-FDBAQ maritime release and Seattle references."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from pyproj import Geod
import requests
import zstandard


CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
SPECIAL = "https://eodata.dataspace.copernicus.eu/eodata"
WSF = "https://wsdot.com/ferries/vesselwatch/VesselWatchHis.aspx"
WSF_DATA = "https://wsdot.com/ferries/vesselwatch/VesselWatchHistory/VesselWatchHis.ashx"
NOAA = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/"
ANNOUNCEMENT = "https://dataspace.copernicus.eu/news/2026-11-3-copernicus-sentinel-1-sar-dataset-acquired-without-onboard-fdbaq-compression"
PAPER = "https://doi.org/10.3390/rs18213682"
WSDOT_COORD = "https://wsdot.wa.gov/publications/manuals/fulltext/m3082/340.pdf#page=6"
NOAA_DOC = "https://www.fisheries.noaa.gov/inport/item/77594"
CASES = {
    "B783": ("20250410T142840","S2-DV","Seattle"),
    "D294": ("20250414T015829","S2-DH","San Francisco"),
    "DCC1": ("20250412T141501","S4-DV","San Francisco"),
    "0AEB": ("20250410T121914","S6-DH","Bangladesh coast"),
    "79AD": ("20250413T063858","S2-DH","English Channel"),
    "5361": ("20250416T112444","S2-DH","Strait of Malacca"),
}
US_AIS_CASES = {x:CASES[x] for x in ("B783","D294","DCC1")}
PREF = 262_144
PACIFIC = ZoneInfo("America/Los_Angeles")
WSF_COHORT = ("Tacoma","Chimacum","Puyallup","Wenatchee","Kitsap","WallaWalla")


def http(url, cap, *, query=None, span=None, form=None, referer=None):
    method = "GET" if form is None else "POST"
    headers = {"Accept-Encoding":"identity"}
    if span is not None:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    if referer is not None:
        headers.update({"Referer":referer,"X-Requested-With":"XMLHttpRequest"})
    address = requests.Request(method,url,params=query).prepare().url
    for _ in range(2):
        try:
            with requests.request(method,url,params=query,data=form,headers=headers,auth=lambda r:r,
                                  timeout=(7,12),stream=True) as response:
                code = response.status_code
                enough = code==(206 if span is not None else 200)
                interval = response.headers.get("Content-Range")
                if span is not None and enough and not re.fullmatch(fr"bytes {span[0]}-{span[1]}/\d+",interval or ""):
                    raise ValueError("Public response disagrees with requested exact byte range")
                data = response.raw.read(cap+1 if enough else min(cap,512),decode_content=True)
            break
        except requests.exceptions.RequestException as error:
            last_error = type(error).__name__
    else:
        return None,dict(url=address,status=None,error=last_error)
    accepted = enough and (len(data)==cap if span is not None else len(data)<=cap)
    return data if accepted else None, dict(url=address,status=code,bytes=len(data),sha256=sha256(data).hexdigest(),
         returned_requested_bytes=accepted,content_range=interval)


def stamp(encoded):
    return datetime.strptime(encoded,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def catalog(id_):
    t,mode,region = CASES[id_]
    raw, cmr = http(CMR,22_000,query={"provider":"ASF","producer_granule_id":f"S1C*{t}*_{id_}*",
                              "options[producer_granule_id][pattern]":"true","page_size":10})
    row, cdse = http(CDSE,24_000,query={"$filter":f"startswith(Name,'S1C_') and contains(Name,'{t}') and endswith(Name,'_{id_}.SAFE')",
                       "$top":10,"$select":"Id,Name,ContentLength,S3Path,ContentDate,GeoFootprint"})
    return id_,dict(sensor="S1C",source= PAPER, mode=mode,site=region,author_start_utc=stamp(t).isoformat(),
        cmr=cmr,cdse=cdse,cmr_exact_time_and_id_matches=len(json.loads(raw)["items"]) if raw is not None else None,
        cdse_exact_time_and_id_matches=len(json.loads(row)["value"]) if row is not None else None,
        author_end_utc=None,product_size_bytes=None,full_physical_water_area_km2=None,qualified_truth=None)


def catalogue_controls():
    know = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7"
    raw,a = http(CMR,50_000,query={"provider":"ASF","producer_granule_id":know,"page_size":5})
    full = "S1C_IW_RAW__0SDV_20250331T094256_20250331T094329_001683_002CF3_C426.SAFE"
    row,b = http(CDSE,40_000,query={"$filter":f"Name eq '{full}'","$top":5,"$select":"Id,Name,ContentLength"})
    return dict(asf={**a,"rows":None if raw is None else len(json.loads(raw)["items"])},
                cdse={**b,"rows":None if row is None else len(json.loads(row)["value"])})


def wsf_export(day, vessel):
    dt = datetime.strptime(day,"%Y-%m-%d")
    shown = dt.strftime("%m/%d/%Y")
    filename = vessel+dt.strftime(".%Y%m%d.%Y%m%d.csv")
    body, receipt = http(WSF_DATA,16_000,form={"FileDownload":json.dumps(dict(Vessel=vessel,DateStart=shown,
                                    DateEnd=shown,Ext="csv",FileName=filename),separators=(",",":"))},referer=WSF)
    if body is None:
        return [], receipt
    rows = list(csv.reader(StringIO(body.decode("utf-8-sig")),skipinitialspace=True))
    if not rows or [x.strip() for x in rows[0]][:7] != ["Vessel","Departing","Arriving","Scheduled Depart","Actual Depart","Est. Arrival","Date"]:
        raise ValueError("Unexpected public vessel history format")
    parsed = []
    for row in rows[1:]:
        _, departure, destination, _, actual, estimated, date, *_ = [x.strip() for x in row]
        if not actual or not actual[0].isdigit():
            continue
        start = datetime.strptime(date+" "+actual,"%m/%d/%Y %H:%M").replace(tzinfo=PACIFIC)
        end = None
        if estimated and estimated[0].isdigit():
            end = datetime.strptime(date+" "+estimated,"%m/%d/%Y %H:%M").replace(tzinfo=PACIFIC)
            if end<start:
                end+=timedelta(days=1)
        parsed.append(dict(departure=departure,destination=destination,start=start,estimated=end))
    return sorted(parsed,key=lambda x:x["start"]), receipt


def wsf_route():
    target = stamp(CASES["B783"][0]).astimezone(PACIFIC)
    with ThreadPoolExecutor(max_workers=4) as pool:
        grouped = list(pool.map(lambda vessel:wsf_export("2025-04-10",vessel),WSF_COHORT))
    windows = []
    for trajectory,proof in grouped:
        for i,event in enumerate(trajectory):
            est = event["estimated"]
            if event["departure"] != "Bainbridge" or event["destination"] != "Colman" or est is None or not event["start"]<=target<=est:
                continue
            nxt = trajectory[i+1] if i+1<len(trajectory) else None
            dep = nxt["start"] if nxt and nxt["departure"]==event["destination"] else None
            windows.append(dict(route="Bainbridge to Seattle",actual_departure_local=event["start"].isoformat(),
              estimated_arrival_local=est.isoformat(), next_actual_departure_from_destination_local=dep.isoformat() if dep else None,
              seconds_after_minute_departure=(target-event["start"]).total_seconds(),
              seconds_before_estimated_arrival=(est-target).total_seconds(),
              source_body_sha256=proof["sha256"], actual_arrival_time_verified=False, ship_position_at_raw_time_verified=False))
    if len(windows)!=1:
        raise ValueError("Expected one independent route record under the fixed sample")
    day2,v = wsf_export("2026-11-30",WSF_COHORT[0])
    # Published WSDOT terminal datums and the rounded article centre.
    bain = (-122-30/60-35.433/3600,47+37/60+21.210/3600)
    seattle = (-122-20/60-21.889/3600,47+36/60+9.098/3600)
    author_centre = (-122.37,47.51)
    geod = Geod(ellps="WGS84")
    distance = lambda a,b:round(geod.inv(*a,*b)[2]/1000,3)
    return dict(source=WSF, coordinate_source=WSDOT_COORD, nominal_author_target_local=target.isoformat(),
          timezone_assumption="Interpret WSDOT-local-minute response as America/Los_Angeles, no offset embedded",
          independent_reference_window=windows, reported_one_minute_not_gnss=True,
          per_sample_response=[(len(rows),p) for rows,p in grouped], records_combined=sum(len(rows) for rows,_ in grouped),
          nautical_nearby_grounding=dict(terminal_direct_distance_km=distance(bain,seattle),
              published_centre_to_departure_terminal_km=distance(author_centre,bain),
              published_centre_to_destination_terminal_km=distance(author_centre,seattle),
              exact_raw_intersection_assessable=False),
          offday_positive_control=dict(records=len(day2),receipt=v))


def noaa_prefix(case):
    dt = stamp(US_AIS_CASES[case][0])
    url = NOAA+"ais-"+dt.date().isoformat()+".csv.zst"
    data, proof = http(url,PREF,span=(0,PREF-1))
    if data is None:
        return case,dict(receipt=proof)
    if data[:4] != bytes.fromhex("28b52ffd"):
        raise ValueError("NOAA public header does not identify a Zstandard frame")
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(data)) as decoded:
        prefix = decoded.read(5_000_001)
    if len(prefix)>5_000_000:
        raise ValueError("NOAA decode bounded prefix exceeds planned uncompressed cap")
    text = prefix[:prefix.rfind(b"\n")].decode("utf-8-sig",errors="replace")
    reader = csv.DictReader(StringIO(text))
    key = next(f for f in reader.fieldnames if f.lower().replace("_","")=="basedatetime")
    times = [datetime.fromisoformat(r[key].replace("Z","+00:00")).replace(tzinfo=timezone.utc) for r in reader]
    total = int(proof["content_range"].rsplit("/",1)[1])
    tail,tail_receipt = http(url,64,span=(total-64,total-1))
    return case,dict(receipt=proof,tail_receipt=tail_receipt,full_object_bytes=total,
        seek_table_footer_visible=tail is not None and tail.endswith(bytes.fromhex("b1ea928f")),
        prefix_csv_rows=len(times),prefix_earliest_utc=min(times).isoformat(),prefix_latest_utc=max(times).isoformat(),
        prefix_clock_backward_steps=sum(a>b for a,b in zip(times,times[1:])),
        exact_target_plus_minus_180s_in_prefix=sum(abs((q-dt).total_seconds())<=180 for q in times),
        complete_source_available_anonymously_as_object=True,scoring_truth_admitted=False)


def main():
    with ThreadPoolExecutor(max_workers=6) as pool:
        all_cases = dict(pool.map(catalog,CASES))
        wsf = pool.submit(wsf_route)
        coast = dict(pool.map(noaa_prefix,US_AIS_CASES))
        controls = pool.submit(catalogue_controls)
        _, release = http(ANNOUNCEMENT,280_000)
        _, gate = http(SPECIAL,2_000,query={"list-type":2,"prefix":"Sentinel-1/SAR/S1CD_Uncompressed/","max-keys":1})
        result = dict(six_appendix_maritime_candidates=all_cases, positive_catalogue_controls=controls.result(),
             official_release=release, uncompressed_special_prefix=gate, published_total_source_products=65,
             public_assessment_does_not_include_IW=True, independent_wsf=wsf.result(),
             anonymous_noaa_point_archive=coast, noaa_source_description=NOAA_DOC,
             exact_native_raw_echo_bytes=0, complete_whole_water_independent_area_km2=None, formal_scores_computed=False)
    Path(__file__).with_name("receipt.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
