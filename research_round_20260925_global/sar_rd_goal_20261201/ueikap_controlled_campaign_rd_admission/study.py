"""Check controlled UEIKAP field campaign windows against public raw SAR catalogs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import md5, sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
NBS = "https://nbstds.met.no/thredds/fileServer/nbsArchive"
ZENODO = "https://zenodo.org/api/records/18391027"
CAMPAIGN_PAPER = "https://doi.org/10.1016/j.apor.2026.105245"
# Published campaign place names. Screening rectangles include the nearby public coast.
SEARCH_AREAS = {
    "Castellammare": (14.35,40.65,14.57,40.79),
    "Agropoli": (14.84,40.29,15.08,40.44),
    "Genoa": (8.82,44.27,9.10,44.44),
}
# Table 2 early/evening slots only. The study assigns mid-morning to Sentinel-2.
WINDOWS = [
    ("2025-06-05","Castellammare","04:30","05:30"),
    ("2025-09-16","Castellammare","04:30","05:30"),
    ("2025-09-16","Castellammare","16:30","18:30"),
    ("2025-10-15","Agropoli","04:30","05:30"),
    ("2025-10-16","Agropoli","04:30","05:30"),
    ("2025-10-19","Agropoli","16:00","18:30"),
    ("2025-10-22","Agropoli","16:00","18:30"),
    ("2025-11-09","Agropoli","04:30","05:30"),
    ("2025-11-09","Agropoli","16:00","17:30"),
    ("2025-11-12","Genoa","04:30","05:30"),
    ("2025-11-12","Genoa","16:00","17:30"),
]


def fetch(url, cap, span=None):
    headers = {"Accept-Encoding":"identity", "User-Agent":"open scientific source audit/1.0"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    with urlopen(Request(url, headers=headers),timeout=14) as f:
        body = f.read(cap+1)
        status = f.status
        value = f.headers.get("Content-Range")
    if len(body)>cap:
        raise ValueError("Endpoint exceeded bounded reading")
    return body, {"http":status,"bytes":len(body),"sha256":sha256(body).hexdigest(),"content_range":value}


def catalog(slot):
    date, name, start, stop = slot
    x0,y0,x1,y1 = SEARCH_AREAS[name]
    geom = f"{x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}"
    request_filter = (f"Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_RAW_') and "
                      f"ContentDate/Start ge {date}T{start}:00Z and ContentDate/Start le {date}T{stop}:00Z and "
                      f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({geom}))')")
    url = CDSE+"?"+urlencode({"$filter":request_filter,"$select":"Id,Name,ContentDate","$top":20})
    b,r = fetch(url,64_000)
    entries=json.loads(b)
    if any("nextLink" in k for k in entries):
        raise ValueError("Unexpected incomplete published census of radar products")
    found=[]
    for entry in entries["value"]:
        product=entry["Name"].removesuffix(".SAFE")
        if product[0:3] not in ("S1A","S1C","S1D") or "_IW_RAW_" not in product:
            raise ValueError("Catalogue product mode or spacecraft is inconsistent")
        start_utc = datetime.fromisoformat(entry["ContentDate"]["Start"].replace("Z","+00:00"))
        if start_utc.date().isoformat()!=date or not start<=start_utc.strftime("%H:%M")<=stop:
            raise ValueError("Product start is outside the selected field time")
        found.append({"product":product,"cdse_uuid":entry["Id"],"archive_utc":entry["ContentDate"]})
    return {"site":name,"date":date,"window_utc":[start,stop],"query":url,"receipt":r,"candidates":found}


def nbs_prefix(item):
    name=item["product"]
    first=datetime.strptime(name.split("_")[5],"%Y%m%dT%H%M%S")
    url=f"{NBS}/{name[:3]}/{first:%Y/%m/%d}/IW/{name}.zip"
    try:
        b,r=fetch(url,64,(0,63))
        if r["http"]!=206 or not r["content_range"].startswith("bytes 0-63/"):
            raise ValueError("Missing exact range")
        r["zip_prefix"]=b.startswith(b"PK\x03\x04")
    except (OSError,ValueError) as e:
        r={"failure_type":type(e).__name__,"http_error":getattr(e,"code",None),"bytes":0}
    return {"product":name,"url":url,"receipt":r}


def run():
    with ThreadPoolExecutor(6) as e:
        queries = list(e.map(catalog,WINDOWS))
        b,record_read=fetch(ZENODO,120_000)
        content=json.loads(b)
        files={x["key"]:x["size"] for x in content["files"]}
        readme,readme_receipt=fetch(ZENODO+"/files/README_UEIKAP.md/content",8000)
        if md5(readme).hexdigest()!="54c68c9581314f24921de8072d2adf8f":
            raise ValueError("Campaign dataset README changed, re-check sources")
        sources={x["product"]:x for q in queries for x in q["candidates"]}
        prefix=list(e.map(nbs_prefix,sources.values()))
    return {"paper":CAMPAIGN_PAPER,"dataset":ZENODO,"open_dataset_file_bytes":files,"zenodo_record":record_read,
            "zenodo_readme":readme_receipt,"scope_rectangles_wsen_to_screen_not_survey_footprints":SEARCH_AREAS,
            "radar_slots":queries,"nbs_exact_zip_prefixes":prefix,"scientific_packet_bytes":0,
            "open_full_survey_census_with_exact_clock_found":False,"formal_independently_scored_area_km2":0.0}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    receipt=run()
    with args.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"candidate_slots":sum(bool(t["candidates"]) for t in receipt["radar_slots"]),
                      "raw_prefix_pass":sum(x["receipt"].get("zip_prefix",False) for x in receipt["nbs_exact_zip_prefixes"]),
                      "formal_area_km2":receipt["formal_independently_scored_area_km2"]}))
