"""Bounded recheck of local ASF burst metadata for two controlled campaign days."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.parse import urlencode
from study import fetch

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
ENDPOINT = "https://download.dataspace.copernicus.eu/odata/v1/Products"
CASES = [
    ("2025-06-05", "05:10:30", "05:12:20"),
    ("2025-09-16", "16:56:30", "16:59:00"),
]
POINT = "14.45,40.71"
SHORT_IDS = {"A1D8","A670","A14C"}


def burst(case):
    date, start, stop = case
    args = {"short_name":"SENTINEL-1_BURSTS","temporal":f"{date}T{start}Z,{date}T{stop}Z",
            "point":POINT,"page_size":50}
    query=CMR+"?"+urlencode(args)
    raw, read=fetch(query,180000)
    items=json.loads(raw)["items"]
    if len(items)>=args["page_size"]:
        raise ValueError("Unverified result truncation")
    return {"query":query,"near_coastal_reference_not_ship":POINT,"receipt":read,
            "bursts":[{"id":x["meta"]["concept-id"],"name":x["umm"]["GranuleUR"],
                       "range_time":x["umm"]["TemporalExtent"]["RangeDateTime"]}
                      for x in items]}


def cdse(item):
    ident=item["cdse_uuid"]
    url=f"{ENDPOINT}({ident})/$value"
    try:
        _, result=fetch(url,64,(0,63))
    except OSError as error:
        result={"http":getattr(error,"code",None),"bytes":0,"failure":type(error).__name__}
    return {"product":item["product"],"url":url,"receipt":result}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--campaign",type=Path,default=Path(__file__).with_name("receipt.json"))
    args=cli.parse_args()
    r=json.loads(args.campaign.read_bytes())
    candidates=[c for s in r["radar_slots"] for c in s["candidates"] if c["product"].split("_")[-1] in SHORT_IDS]
    with ThreadPoolExecutor(5) as pool:
        b=pool.map(burst,CASES)
        d=pool.map(cdse,candidates)
        entry={"asf_nominal_bursts":[*b],"cdse_archive_access":[*d],"formal_scoreable_area_km2":0.0}
    with args.output.open("x",encoding="utf-8") as file:
        file.write(json.dumps(entry,indent=2,sort_keys=True)+"\n")
    print([(len(x["bursts"])) for x in entry["asf_nominal_bursts"]])
