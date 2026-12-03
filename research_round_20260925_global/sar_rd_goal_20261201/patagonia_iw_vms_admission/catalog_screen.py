"""Verify official same-take SLC bursts and limitations of other L0 publications."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import requests
from shapely.geometry import shape

from probe import CATALOG, get_catalogue

BURSTS = CATALOG.replace("/Products", "/Bursts")
SLC = {
    "183F":"9484cbcc-c1d0-48d8-0de6-0107564821f2",
    "41E4":"9484cbcc-c1d0-48d8-0de6-010756482708",
    "9DC9":"9484cbcc-c1d0-48d8-0de6-01075648224a",
}
MPC_STEM = "S1C_IW_RAW__0SDV_20260312T044558_20260312T044631_006726_00D957_D0EB"
MPC = ("https://sentiwiki.copernicus.eu/__attachments/"
       "a_f572669102367ee701c9d0dcb7a31856f75b36aa896a0d49719b6b6faafd27bb/"
       "DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip")
ROUTES = {
    "uncompressed_s3": "https://eodata.dataspace.copernicus.eu/eodata?list-type=2&prefix=Sentinel-1%2FSAR%2FS1CD_Uncompressed%2F&max-keys=1",
    "eopf_test_package": "https://gitlab.eopf.copernicus.eu/api/v4/projects/L0%2Fl0/packages/generic/l0-e2e-inputs/1.0.0/s1.zip",
    "eopf_raw_collection": "https://stac.core.eopf.eodc.eu/collections/sentinel-1-l0-raw",
}


def get_json(url, params, cap):
    with requests.get(url,params=params,headers={"Accept-Encoding":"identity"},
                      stream=True,timeout=(5,15)) as response:
        response.raise_for_status()
        body = response.raw.read(cap+1)
        assert len(body)<=cap
    return json.loads(body)


def product_bursts(case, area, clocks):
    suffix, uid = case
    parent = get_json(CATALOG+f"({uid})",None,80000)
    assert parent["Name"].endswith(suffix+".SAFE") and "_001683_002CF3_" in parent["Name"]
    response = get_json(BURSTS,{"$filter":f"ParentProductId eq {uid}","$top":100},350000)
    entries = response["value"]
    assert "@odata.nextLink" not in response
    result = {"VH": [], "VV": []}
    for row in entries:
        assert row["ParentProductId"] == uid
        if row["SwathIdentifier"] not in ('IW1','IW2','IW3'):
            continue
        polarisation = row["PolarisationChannels"]
        start,end = (datetime.fromisoformat(row["ContentDate"][key].removesuffix("Z")) for key in ("Start","End"))
        geometry = shape(row["GeoFootprint"])
        exact = (clocks[0] <= end and start <= clocks[1]) and area.intersects(geometry)
        result[polarisation].append((row["SwathIdentifier"],exact))
    return dict(source=BURSTS,parent_id=uid,parent_name=parent["Name"],utc=parent["ContentDate"],
                catalogue_bursts=len(entries),rows_per_polarisation={pol:len(a) for pol,a in result.items()},
                overlapping_time_and_parent_raw_footprint={pol:{sw:sum(b==sw and overlap for b,overlap in a)
                for sw in ("IW1","IW2","IW3")} for pol,a in result.items()})


def sample_access():
    records = {}
    for key, header in (("front","bytes=0-63"),("suffix","bytes=-65536")):
        with requests.get(MPC,headers={"Range":header,"Accept-Encoding":"identity","Cache-Control":"no-cache"},
                          stream=True,allow_redirects=False,timeout=(5,15)) as r:
            data = r.raw.read(64) if r.status_code in (200,206) else b""
            records[key] = dict(status=r.status_code,received_bytes=len(data),etag=r.headers.get("ETag"),
                                actual_range=r.headers.get("Content-Range"),sha256=sha256(data).hexdigest(),
                                starts_with_local_zip_header=data.startswith(b"PK\x03\x04"))
    item, = get_json(CATALOG,{"$filter":f"Name eq '{MPC_STEM}.SAFE'","$top":2},20000)["value"]
    controls = {}
    for label,url in ROUTES.items():
        with requests.get(url,headers={"Range":"bytes=0-31","Accept-Encoding":"identity"},
                          stream=True,allow_redirects=False,timeout=(5,13)) as r:
            controls[label] = dict(source=url,status=r.status_code,range_response=r.headers.get("Content-Range"))
    return dict(source=MPC,attempts=records,sample_raw_id=MPC_STEM,cdse_id=item["Id"],utc=item["ContentDate"],
                footprint_public=item["GeoFootprint"],fetched_radar_bytes=0,other_public_routes=controls)


def run():
    area,clocks,_ = get_catalogue()
    with ThreadPoolExecutor(4) as pool:
        evaluation = {case:pool.submit(product_bursts,(case,uid),area,clocks) for case,uid in SLC.items()}
        alternate = pool.submit(sample_access)
        return dict(patagonia_burst_geometry={key:path.result() for key,path in evaluation.items()},
                    mpc_decoding_2026=alternate.result())


if __name__ == "__main__":
    result=run()
    with Path(__file__).with_name("catalog_screen.json").open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False),flush=True)
