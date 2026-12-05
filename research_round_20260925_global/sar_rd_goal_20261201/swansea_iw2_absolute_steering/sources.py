"""Read exact Swansea packet, catalogue, production and Earth-orientation references."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import requests
import shapely

HERE = Path(__file__).resolve().parent
WATER = HERE.parent / "swansea_iw2_water_support"
API = runpy.run_path(str(WATER / "sources.py"))
GEO, SOURCE = API["GEO"], API["SOURCE"]
EOP = "https://maia.usno.navy.mil/ser7/finals2000A.all"
BURSTS = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
CONCEPT = "G3012741605-ASF"
KEY = "S1A_IW_SLC__1SDV_20201203T180618_20201203T180646_035525_04274E_34D7"
TARGET_ROWS = slice(808,872)
PACKET_COUNT = 1548


def load_previous(name):
    data = (WATER/name).read_bytes()
    return json.loads(data),sha256(data).hexdigest()


def packet_headers():
    url = SOURCE.BASE + "burst_8/zarr.json?swansea_abs_header_prefix=2920000"
    raw,receipt = SOURCE.read(url,2_920_000,prefix=2_920_000,class_="packet_metadata")
    packets = SOURCE.packets(raw,PACKET_COUNT)
    h = packets[0]
    keys = ("pri","rank","swst","swath_number","range_decimation","samples_per_line",
            "instrument_configuration_id","elevation_beam_address")
    expected = tuple(h[k] for k in keys)
    if not all(tuple(p[k] for k in keys) == expected and p["sync_marker_valid"] and not p["ssb_flag"]
               and not p["error_flag"] and p["signal_type_name"] == "echo" for p in packets):
        raise ValueError("Whole public packet sequence failed configuration and signal type checks")
    t = np.array([p["coarse_time"]-SOURCE.GPS_AT_EPOCH+p["fine_time"] for p in packets])
    codes = np.array([p["azimuth_beam_address"] for p in packets])
    indices = np.array([p["pri_count"]-h["pri_count"] for p in packets])
    if not np.array_equal(indices,np.arange(PACKET_COUNT)) or np.max(abs(np.diff(t)-h["pri"]))>1/65536:
        raise ValueError("Whole group packet timing differs from selected stored array")
    if min(codes)<0 or max(codes)>1023 or min(np.diff(codes))<0:
        raise ValueError("Whole public address sequence did not represent monotone forward steering")
    return h,t,codes,receipt


def eop():
    start,end = 3_290_000,3_292_200
    header = {"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
    with requests.get(EOP,headers=header,auth=lambda r:r,timeout=(6,12),stream=True,allow_redirects=False) as r:
        interval = r.headers.get("Content-Range","")
        if r.status_code != 206 or not interval.startswith(f"bytes {start}-{end}/"):
            raise ValueError("USNO did not return the declared EOP byte interval")
        body = r.raw.read(end-start+2)
    if len(body)!=end-start+1:
        raise ValueError("Unexpected Bulletin A/B body length")
    rows = {}
    for line in body.splitlines()[1:-1]:
        day = int(float(line[7:15]))
        if day in (59186,59187):
            if len(line)!=187:
                raise ValueError("Malformed EOP final row")
            rows[day] = [float(line[a:b]) for a,b in ((134,144),(144,154),(154,165),(165,175),(175,185))]
    if sorted(rows)!=[59186,59187]:
        raise ValueError("Missing exact date bracketing EOP")
    return rows,dict(url=EOP,http=206,content_range=interval,bytes=len(body),sha256=sha256(body).hexdigest())


def status(url):
    with requests.get(url,headers={"Range":"bytes=0-4095","Accept-Encoding":"identity"},
                      auth=lambda r:r,timeout=(6,12),stream=True,allow_redirects=False) as r:
        from urllib.parse import urlsplit
        return dict(url=url,http=r.status_code,bytes=0,content_range=r.headers.get("Content-Range"),
                    redirect_hostname=urlsplit(r.headers.get("Location","")).hostname)


def catalog():
    q0 = {"concept_id":CONCEPT,"page_size":1}
    q1 = {"$filter":("DatatakeID eq 272206 and PlatformSerialIdentifier eq 'A' and SwathIdentifier eq 'IW2' "
                     "and PolarisationChannels eq 'VV' and BurstId eq 219393"),"$top":10}
    with ThreadPoolExecutor(max_workers=3) as pool:
        f0 = pool.submit(SOURCE.read,SOURCE.CMR.replace(".json",".umm_json"),18000,params=q0)
        f1 = pool.submit(SOURCE.read,BURSTS,15000,params=q1)
        fc = pool.submit(API["catalogue"])
        b0,r0 = f0.result()
        b1,r1 = f1.result()
        poly,_,r2 = fc.result()
    umm, = json.loads(b0)["items"]
    cdse, = json.loads(b1)["value"]
    prod = umm["umm"]
    a = {x["Name"]:x["Values"][0] for x in prod["AdditionalAttributes"]}
    asf = prod["TemporalExtent"]["RangeDateTime"]
    if (umm["meta"]["concept-id"]!=CONCEPT or cdse["ParentProductName"]!=KEY+".SAFE"
            or int(a["BURST_ID_ABSOLUTE"])!=cdse["AbsoluteBurstId"]
            or int(a["BURST_ID_RELATIVE"])!=cdse["BurstId"]
            or int(a["LINES_PER_BURST"])!=cdse["LinesPerBurst"]
            or int(a["SAMPLES_PER_BURST"])!=cdse["SamplesPerBurst"]
            or not shapely.equals(poly,shapely.geometry.shape(cdse["GeoFootprint"]))):
        raise ValueError("ASF and CDSE burst identity or geometry does not agree")
    issue = next(q["URL"] for q in prod["RelatedUrls"] if q.get("Format")=="XML")
    sensing = SOURCE.sec(asf["BeginningDateTime"])
    focused = SOURCE.sec(a["AZIMUTH_TIME"])
    step = float(a["AZIMUTH_TIME_INTERVAL"])
    lines = int(a["LINES_PER_BURST"])
    return dict(asf_concept=CONCEPT,asf_sensing_begin_utc=asf["BeginningDateTime"],
                asf_catalog_end_utc=asf["EndingDateTime"],asf_focused_first_line_utc=a["AZIMUTH_TIME"],
                focused_lines=lines,focused_step_seconds=step,
                asf_focused_midpoint_utc=SOURCE.iso(focused+(lines-1)*step/2),
                asf_focused_clock=(focused,focused+(lines-1)*step/2),
                asf_raw_sensing_clock=sensing,cdse_begin_utc=cdse["BeginningDateTime"],
                cdse_end_utc=cdse["EndingDateTime"],cdse_first_focused_utc=cdse["AzimuthTime"],
                cdse_minus_asf_begin_s=SOURCE.sec(cdse["BeginningDateTime"])-sensing,
                cdse_minus_asf_focused_s=SOURCE.sec(cdse["AzimuthTime"])-focused,
                cdse_relative_focused_to_sensing_agrees=abs(SOURCE.sec(cdse["BeginningDateTime"])
                -SOURCE.sec(cdse["AzimuthTime"])-(sensing-focused))<1e-8,
                absolute_and_relative_identifiers=[cdse["AbsoluteBurstId"],cdse["BurstId"]],
                provider_geometry_agrees=True, annotation_xml_probe=status(issue)),[r0,r1,r2]


def production():
    with ThreadPoolExecutor(max_workers=2) as pool:
        main = pool.submit(API["SWANSEA"]["production"],SOURCE)
        cal = pool.submit(API["beam_table"])
        grd = main.result()
        rate,passes,receipts = cal.result()
    rows = grd["grd"].findall(".//attitudeList/attitude")
    times = np.array([SOURCE.sec(item.findtext("time")) for item in rows])
    q = np.array([[float(item.findtext("q"+str(i))) for i in range(4)] for item in rows])
    expected = {item.findtext("frame") for item in rows}
    g = grd["grd"]
    info = {name:g.findtext(".//"+name) for name in ("attitudeSource","attitudeDataFileUsed","orbitSource")}
    if len(q)<5 or expected!={"GM2000"} or np.any(np.diff(times)<=0) or np.max(abs(np.linalg.norm(q,axis=1)-1))>1e-6:
        raise ValueError("Official same-take attitude failed frame/order/norm checks")
    if info["attitudeSource"]!="Downlink" or info["attitudeDataFileUsed"]!="false":
        raise ValueError("Unexpected GRD attitude production source")
    return grd,rate,passes,times,q,info,grd["receipts"]+receipts


def collect():
    functions = (packet_headers,eop,catalog,production,API["geoid_tile"])
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(fn) for fn in functions]
        items = []
        for fn,job in zip(functions,jobs,strict=True):
            items.append(job.result())
            print("Public source verified",fn.__name__,flush=True)
    return items
