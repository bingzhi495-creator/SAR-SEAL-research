"""Check native Valencia IW3 packet UTC against two official SLC burst catalogues."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

import requests
from urllib3.exceptions import HTTPError

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"valencia_port_target_window"))
import target_window as target

PARENT="S1C_IW_SLC__1SDV_20250505T180148_20250505T180215_002199_004AB4_8FE2"
NEXT_P="S1C_IW_SLC__1SDV_20250505T180213_20250505T180240_002199_004AB4_69E5"
STAC=f"https://stac.dataspace.copernicus.eu/v1/collections/sentinel-1-slc/items/{PARENT}"
BURST_URL="https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
CDSE_FILTER=("DatatakeID eq 19124 and PlatformSerialIdentifier eq 'C' and SwathIdentifier eq 'IW3' and "
            "PolarisationChannels eq 'VH' and ContentDate/Start ge 2025-05-05T18:01:44.000000Z and "
            "ContentDate/Start lt 2025-05-05T18:02:21.000000Z")
CMR="https://cmr.earthdata.nasa.gov/search/granules.umm_json"
LINKS={219318:"G3522283249-ASF",219319:"G3522283156-ASF"}
FIRST=219318
GROUPS=tuple(range(5,33,3))
ASTA="https://sentinel1-burst.asf.alaska.edu"

def moment(s):
    z=datetime.fromisoformat(s.replace("Z","+00:00"))
    return z if z.tzinfo else z.replace(tzinfo=timezone.utc)

def us(delta):
    return (delta.days*86400+delta.seconds)*1_000_000+delta.microseconds

def when(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00","Z")

def body(url,params,cap):
    for proxy in (False,True):
        try:
            with requests.Session() as client:
                client.trust_env=proxy
                with client.get(url,params=params,auth=lambda r:r,allow_redirects=False, stream=True,timeout=(5,12)) as r:
                    r.raise_for_status()
                    raw=r.raw.read(cap+1,decode_content=True)
                    if not 0<len(raw)<=cap:
                        raise ValueError("Real metadata response exceeds scope")
                    return json.loads(raw),dict(url=r.url,http_status=r.status_code,
                               body_bytes=len(raw),sha256=sha256(raw).hexdigest())
        except (requests.RequestException,HTTPError):
            continue
    raise OSError("Anonymous public catalog did not supply metadata")

def native_header(group):
    reader=target.Reader()
    url=f"{target.BUCKET}{target.model.PRODUCT}/burst_{group}/zarr.json"
    raw,_=reader.read(url,8192,span=(0,8192))
    _,_,r=next(target.packet_json(raw.decode("ascii")))
    flags=tuple(r[k] for k in ("swath_number","rx_channel_id","ecc_num","instrument_configuration_id",
                                "ssb_flag","signal_type_name","sync_marker_valid","error_flag"))
    if flags!=(12,1,8,5,False,"echo",True,False):
        raise ValueError("Not an internally valid matching IW3 VH header")
    return dict(raw_group=group, utc=when(target.model.time_utc(r)), header_bytes=reader.used,
                sha256=sha256(raw).hexdigest(), header_url=url, header_http_status=206)

def umm(bid):
    data, receipt=body(CMR,{"concept_id":LINKS[bid],"page_size":3},20000)
    item,=data["items"]
    if item["meta"]["concept-id"]!=LINKS[bid]:
        raise ValueError("Unexpected ASF burst metadata concept")
    prod=item["umm"]
    a={x["Name"]:x["Values"][0] for x in prod["AdditionalAttributes"]}
    if not prod["GranuleUR"].endswith("VH_8FE2-BURST") or int(a["BURST_ID_RELATIVE"])!=bid:
        raise ValueError("ASF metadata is not matched to the exact native reference")
    times=prod["TemporalExtent"]["RangeDateTime"]
    return dict(receipt,concept=LINKS[bid], granule=prod["GranuleUR"], abs_id=int(a["BURST_ID_ABSOLUTE"]),
                start_utc=times["BeginningDateTime"], end_utc=times["EndingDateTime"],
                first_focused_line_utc=when(moment(a["AZIMUTH_TIME"])),
                anc_from_first_focused_line_s=float(a["AZIMUTH_ANX_TIME"]),
                product_ascending_node_time=a["ASC_NODE_TIME"],
                focused_line_spacing_s=float(a["AZIMUTH_TIME_INTERVAL"]), lines=int(a["LINES_PER_BURST"]),
                issued_xml_link=next(q["URL"] for q in prod["RelatedUrls"] if q.get("Format")=="XML"))

def access_status(url,method):
    try:
        with requests.Session() as s:
            s.trust_env=False
            with s.request(method,url,headers={"Range":"bytes=0-16383"} if method=="GET" else {},
                           auth=lambda r:r,allow_redirects=False,stream=True,timeout=(5,10)) as r:
                return dict(url=url, request_method=method, status=r.status_code,
                            content_range=r.headers.get("Content-Range"),
                            redirect_hostname=urlsplit(r.headers.get("Location","")).hostname, body_bytes=0)
    except requests.RequestException as error:
        return dict(url=url,request_method=method,status=None,transport_error=type(error).__name__,body_bytes=0)

def catalog_stac(afs):
    obj,receipt=body(STAC,{},65000)
    if obj["id"]!=PARENT:
        raise ValueError("Unexpected CDSE official product annotation path")
    xml=obj["assets"]["schema-product-iw3-vh"]
    alt=xml["alternate"]["https"]
    if urlsplit(alt["href"]).hostname!="download.dataspace.copernicus.eu":
        raise ValueError("Unexpected metadata provider in published alternate")
    s3=xml["href"]
    if not s3.startswith("s3://eodata/Sentinel-1/SAR/IW_SLC__1S/"):
        raise ValueError("Unexpected exact CDSE IW3 annotation path")
    direct=s3.removeprefix("s3://eodata/")
    routes=[(alt["href"],"GET"),(f"https://eodata.dataspace.copernicus.eu/{direct}","GET"),
            (f"https://s3.dataspace.copernicus.eu/eodata/{direct}","GET"),(afs[219319]["issued_xml_link"],"HEAD")]
    with ThreadPoolExecutor(4) as workers:
        results=list(workers.map(lambda job: access_status(*job),routes))
    return dict(receipt, published_annotation_s3_path=s3, listed_https_auth_refs=alt["auth:refs"],
                zero_body_download_probe_statuses=results, xml_bytes_decoded=0)

def compare(cdata,afs,index):
    lookup={r["BurstId"]:r for r in cdata["value"]}
    summary=[]
    for p,g in enumerate(GROUPS):
        bid=FIRST+p
        x=lookup[bid]
        wanted=PARENT if g<32 else NEXT_P
        if (x["PlatformSerialIdentifier"],x["ParentProductName"],x["SwathIdentifier"],
                x["PolarisationChannels"],x["DatatakeID"]) != ("C",wanted+".SAFE","IW3","VH",19124):
            raise ValueError("Catalog metadata disagrees with exact native product binding")
        pub_start=moment(x["BeginningDateTime"])
        pub_az=moment(x["AzimuthTime"])
        native=moment(index[g]["utc"])
        if abs(us(native-pub_start))>20:
            raise ValueError("Raw pulse did not match the intended sensing start within one header tick")
        row=dict(index[g], rel_burst_id=bid, absolute_burst_id=x["AbsoluteBurstId"], cdse_id=x["Id"],
                 cdse_label_prefix=x["Name"].partition("-")[0], matched_platform="S1C",
                 same_parent_as_groups_5_29=g<32, cdse_burst_sensing_start_utc=when(pub_start),
                 cdse_burst_catalog_end_utc=x["EndingDateTime"],
                 native_first_packet_minus_sensing_start_microseconds=us(native-pub_start),
                 first_focused_zero_doppler_utc=when(pub_az),
                 catalog_sensing_start_minus_first_focused_line_seconds=(pub_start-pub_az).total_seconds(),
                 ascending_node_reference_implied_by_azimuth_anx_time=when(pub_az-timedelta(seconds=x["AzimuthAnxTime"])))
        if bid in afs:
            a=afs[bid]
            if (moment(a["first_focused_line_utc"])!=pub_az or moment(a["start_utc"])!=pub_start
                    or a["abs_id"]!=x["AbsoluteBurstId"]):
                raise ValueError("ASF and CDSE focused timing are inconsistent for same burst")
            implied=moment(row["ascending_node_reference_implied_by_azimuth_anx_time"])
            row["top_level_ASF_ANX_minus_implied_microseconds"]=us(moment(a["product_ascending_node_time"])-implied)
            row["ASF_CMR_end_minus_CDSE_catalog_end_seconds"]=(moment(a["end_utc"])-moment(x["EndingDateTime"])).total_seconds()
        summary.append(row)
    return summary

def run():
    with ThreadPoolExecutor(8) as ex:
        cat=ex.submit(body,BURST_URL,{"$filter":CDSE_FILTER,"$top":20},50000)
        afjobs={key:ex.submit(umm,key) for key in LINKS}
        hdr={key:ex.submit(native_header,key) for key in GROUPS}
        cdata,creceipt=cat.result()
        afs={key:job.result() for key,job in afjobs.items()}
        xml=ex.submit(catalog_stac,afs)
        index={key:job.result() for key,job in hdr.items()}
        rows=compare(cdata,afs,index)
        paths=xml.result()
    group8=rows[1]
    ep=moment(group8["first_focused_zero_doppler_utc"])
    spacing=afs[219319]["focused_line_spacing_s"]
    validations={}
    for k,dir,name,tkey in (("y3","valencia_grd_second_locality","geometry_lock.json","selected_utc"),
                            ("y4","valencia_port_target_window","target_window.json","selected_source_utc")):
        t=json.loads((ROOT/dir/name).read_bytes())[tkey]
        validations[k]=dict(raw_window_receive_endpoints=t,
                            focused_lattice_index_for_same_UTC_only=[(moment(s)-ep).total_seconds()/spacing for s in t])
    same=[v for v in rows if v["same_parent_as_groups_5_29"]]
    result=dict(state="actual_two_public_slc_clock_catalogues_and_native_headers_compared",
                cdse_burst_catalog=creceipt, exact_asf_umm=afs, slc_xml_asset_status=paths,
                same_parent_s1c_slc=PARENT, verified_raw_header_rows=rows, same_parent_pair_count=len(same),
                max_abs_same_parent_clock_residual_microseconds=max(abs(r["native_first_packet_minus_sensing_start_microseconds"]) for r in same),
                exact_same_utc_through_two_held_windows=validations,
                precise_alignment_or_local_scene_score_computed=False,
                native_waveform_bytes=0, slc_measurement_bytes=0, full_annotation_xml_bytes=0, ais_read=False)
    (HERE/"timing.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print(result["state"],len(same),result["max_abs_same_parent_clock_residual_microseconds"],paths,validations,flush=True)

if __name__=="__main__":
    run()
